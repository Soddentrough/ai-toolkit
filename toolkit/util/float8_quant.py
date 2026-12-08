"""ComfyUI-style and rowwise float8 weight storage as Ostris backends.

- ``float8_e4m3fn`` (``Float8Quantizer``): matches the comfy_quant
  ``{"format": "float8_e4m3fn", "full_precision_matrix_mult": true}`` layout:
  the weight stored as ``torch.float8_e4m3fn`` plus one fp32 per-tensor scale,
  matmuls running on the dequantized weight (W8A16 numerics).
- ``fp8_rowwise`` (``Float8RowwiseQuantizer``): per-output-row ``float8_e4m3fn``
  weights plus fp32 per-row scales (matching ``torchao`` ``Float8Tensor`` /
  ``PerRow``). Forward executes native W8A8 ``torch._scaled_mm`` with fused
  Triton rowwise FP8 activation quantization (when available) and an analytic STE
  backward in ``grad.dtype``.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from toolkit.print import print_acc
from toolkit.util.ostris_quant import OstrisLinear, OstrisQuantizer

FLOAT8_QTYPES = ["float8_e4m3fn", "fp8_rowwise"]

F8_MAX = torch.finfo(torch.float8_e4m3fn).max


class Float8Quantizer(OstrisQuantizer):
    """fp8_e4m3 weight + fp32 per-tensor scale, dequantized matmul."""

    def quantize_(self, module: torch.nn.Linear, weight_fp32: torch.Tensor) -> None:
        scale = (weight_fp32.abs().max() / F8_MAX).clamp(min=1e-12)
        q = (weight_fp32 / scale).clamp(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn)
        self.attach_(module, q, scale)

    @staticmethod
    def attach_(
        module: torch.nn.Module,
        qweight: torch.Tensor,  # float8_e4m3fn (out, in)
        scale: torch.Tensor,  # fp32 scalar
    ) -> None:
        """Register the quantized representation on the module. Used both by
        quantize_ and by importers of pre-quantized checkpoints."""
        module.register_buffer("f8_qdata", qweight.contiguous(), persistent=False)
        module.register_buffer(
            "f8_scale",
            scale.detach().float().clone().reshape(1).view(torch.uint8),
            persistent=False,
        )

    def dequantize(self, module: "OstrisLinear") -> torch.Tensor:
        scale = module.f8_scale.view(torch.float32)[0]
        return module.f8_qdata.to(torch.float32) * scale

    @torch.no_grad()
    def requantize_(self, module: "OstrisLinear", fp_weight: torch.Tensor) -> None:
        w = fp_weight.to(torch.float32)
        scale = (w.abs().max() / F8_MAX).clamp(min=1e-12)
        module.f8_qdata.copy_((w / scale).clamp(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn))
        module.f8_scale.copy_(scale.reshape(1).view(torch.uint8))


_triton_fp8_ok_cache: dict[str, bool] = {}
_fp8_rowwise_mm_ok_cache: dict[str, bool] = {}
_warned_no_fp8_mm = False

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _rowwise_fp8_quant_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        stride_xm,
        stride_qm,
        N_COLS: tl.constexpr,
        F8_MAX_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N_COLS
        x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / F8_MAX_VAL, 1e-12)
        q = tl.clamp(x / scale, -F8_MAX_VAL, F8_MAX_VAL).to(tl.float8e4nv)
        tl.store(Q_ptr + row * stride_qm + offs, q, mask=mask)
        tl.store(S_ptr + row, scale)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _triton_fp8_quant_available(device) -> bool:
    device = torch.device(device)
    if not _HAS_TRITON or device.type != "cuda" or not torch.cuda.is_available():
        return False
    key = str(device)
    if key in _triton_fp8_ok_cache:
        return _triton_fp8_ok_cache[key]
    try:
        x = torch.ones((2, 64), device=device, dtype=torch.bfloat16)
        q = torch.empty((2, 64), device=device, dtype=torch.float8_e4m3fn)
        s = torch.empty((2, 1), device=device, dtype=torch.float32)
        _rowwise_fp8_quant_kernel[(2,)](
            x, q, s, x.stride(0), q.stride(0), 64, float(F8_MAX), BLOCK_N=64, num_warps=2
        )
        _triton_fp8_ok_cache[key] = True
    except Exception:
        _triton_fp8_ok_cache[key] = False
    return _triton_fp8_ok_cache[key]


def _quantize_fp8_rows_eager(x2d: torch.Tensor):
    amax = x2d.abs().amax(dim=1, keepdim=True).float()
    scale = (amax / F8_MAX).clamp(min=1e-12)
    q = (x2d.float() / scale).clamp(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _quantize_fp8_rows(x2d: torch.Tensor):
    m, k = x2d.shape
    if (
        m > 0
        and k <= 16384
        and x2d.is_cuda
        and _triton_fp8_quant_available(x2d.device)
    ):
        xc = x2d if x2d.stride(1) == 1 else x2d.contiguous()
        q = torch.empty((m, k), device=x2d.device, dtype=torch.float8_e4m3fn)
        s = torch.empty((m, 1), device=x2d.device, dtype=torch.float32)
        block_n = max(64, triton.next_power_of_2(k))
        num_warps = 8 if block_n >= 2048 else (4 if block_n >= 512 else 2)
        _rowwise_fp8_quant_kernel[(m,)](
            xc, q, s, xc.stride(0), q.stride(0), k, float(F8_MAX),
            BLOCK_N=block_n, num_warps=num_warps,
        )
        return q, s
    return _quantize_fp8_rows_eager(x2d)


def _fp8_rowwise_gemm_supported(device) -> bool:
    global _warned_no_fp8_mm
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        supported = False
    else:
        key = str(device)
        if key not in _fp8_rowwise_mm_ok_cache:
            try:
                a = torch.zeros((16, 64), dtype=torch.float8_e4m3fn, device=device)
                b = torch.zeros((16, 64), dtype=torch.float8_e4m3fn, device=device).t()
                sa = torch.ones((16, 1), dtype=torch.float32, device=device)
                sb = torch.ones((1, 16), dtype=torch.float32, device=device)
                torch._scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16, use_fast_accum=True)
                _fp8_rowwise_mm_ok_cache[key] = True
            except Exception as e:
                print_acc(f"Float8Rowwise probe failed: {type(e).__name__}: {e}")
                _fp8_rowwise_mm_ok_cache[key] = False
        supported = _fp8_rowwise_mm_ok_cache[key]
    if not supported and not _warned_no_fp8_mm:
        _warned_no_fp8_mm = True
        print_acc(
            f"Float8Rowwise: native rowwise FP8 torch._scaled_mm is unavailable on {device}; "
            "falling back to dequantized matmuls."
        )
    return supported


def _scaled_mm_rowwise(
    x2d: torch.Tensor,
    qdata_u8: torch.Tensor,
    w_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    aq, a_scales = _quantize_fp8_rows(x2d)
    qdata = qdata_u8.view(torch.float8_e4m3fn)
    out = torch._scaled_mm(
        aq,
        qdata.t(),
        a_scales,
        w_scales.t(),
        out_dtype=out_dtype,
        use_fast_accum=True,
    )
    if bias is not None:
        out = out + bias.to(out_dtype)
    return out


@torch.library.custom_op("ostris::fp8_rowwise_linear_ste", mutates_args=())
def _fp8_rowwise_linear_ste_op(
    x2d: torch.Tensor,
    qdata_u8: torch.Tensor,
    w_scales_u8: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: str,
) -> torch.Tensor:
    return _scaled_mm_rowwise(
        x2d,
        qdata_u8,
        w_scales_u8.view(torch.float32),
        bias,
        getattr(torch, out_dtype),
    )


@_fp8_rowwise_linear_ste_op.register_fake
def _fp8_rowwise_linear_ste_fake(x2d, qdata_u8, w_scales_u8, bias, out_dtype):
    return torch.empty(
        (x2d.shape[0], qdata_u8.shape[0]),
        device=x2d.device,
        dtype=getattr(torch, out_dtype),
    )


def _fp8_rowwise_ste_setup(ctx, inputs, output):
    _, qdata_u8, w_scales_u8, _, _ = inputs
    ctx.save_for_backward(qdata_u8, w_scales_u8)


def _fp8_rowwise_ste_backward(ctx, grad):
    qdata_u8, w_scales_u8 = ctx.saved_tensors
    w_scales = w_scales_u8.view(torch.float32).to(grad.dtype)
    w = qdata_u8.view(torch.float8_e4m3fn).to(grad.dtype) * w_scales
    return grad @ w, None, None, None, None


_fp8_rowwise_linear_ste_op.register_autograd(
    _fp8_rowwise_ste_backward, setup_context=_fp8_rowwise_ste_setup
)


class Float8RowwiseQuantizer(OstrisQuantizer):
    """Per-output-row float8_e4m3fn + fp32 row scales with native W8A8
    torch._scaled_mm forward and BF16 STE backward."""

    wants_fp32_weight = False

    def quantize_(self, module: torch.nn.Linear, weight: torch.Tensor) -> None:
        w = weight.float()
        amax = w.abs().amax(dim=1, keepdim=True)
        scales = (amax / F8_MAX).clamp(min=1e-12)
        q = (w / scales).clamp(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn)
        self.attach_(module, q, scales)

    @staticmethod
    def attach_(
        module: torch.nn.Module,
        qweight: torch.Tensor,  # float8_e4m3fn (out, in)
        scales: torch.Tensor,  # fp32 (out, 1) or (out,)
    ) -> None:
        """Register pre-quantized rowwise FP8 weight & per-row scales.
        Stored as uint8 views so ``module.to(dtype=...)`` cannot cast away
        fp8/fp32 storage."""
        out_f = qweight.shape[0]
        if qweight.dtype != torch.float8_e4m3fn:
            qweight = qweight.view(torch.float8_e4m3fn)
        module.register_buffer("f8r_qdata", qweight.contiguous().view(torch.uint8), persistent=False)
        module.register_buffer(
            "f8r_scales",
            scales.detach().float().clone().reshape(out_f, 1).contiguous().view(torch.uint8),
            persistent=False,
        )

    @staticmethod
    def _qdata(module: "OstrisLinear") -> torch.Tensor:
        return module.f8r_qdata.view(torch.float8_e4m3fn)

    @staticmethod
    def _scales(module: "OstrisLinear") -> torch.Tensor:
        return module.f8r_scales.view(torch.float32)

    def dequantize(self, module: "OstrisLinear") -> torch.Tensor:
        return self._qdata(module).to(torch.float32) * self._scales(module)

    @torch.no_grad()
    def requantize_(self, module: "OstrisLinear", fp_weight: torch.Tensor) -> None:
        w = fp_weight.float()
        amax = w.abs().amax(dim=1, keepdim=True)
        scales = (amax / F8_MAX).clamp(min=1e-12)
        q = (w / scales).clamp(-F8_MAX, F8_MAX).to(torch.float8_e4m3fn)
        module.f8r_qdata.copy_(q.contiguous().view(torch.uint8))
        module.f8r_scales.copy_(scales.reshape(module.out_features, 1).contiguous().view(torch.uint8))

    def forward(self, module: "OstrisLinear", x: torch.Tensor) -> torch.Tensor:
        in_f, out_f = module.in_features, module.out_features
        can_hw = (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and (in_f % 16 == 0)
            and (out_f % 16 == 0)
            and _fp8_rowwise_gemm_supported(x.device)
        )
        if can_hw:
            x2d = x.reshape(-1, in_f)
            if x2d.shape[0] == 0:
                return torch.empty((*x.shape[:-1], out_f), device=x.device, dtype=x.dtype)
            if x.requires_grad:
                out = _fp8_rowwise_linear_ste_op(
                    x2d,
                    module.f8r_qdata,
                    module.f8r_scales,
                    module.bias,
                    str(x.dtype).split(".")[-1],
                )
            else:
                out = _scaled_mm_rowwise(
                    x2d,
                    module.f8r_qdata,
                    self._scales(module),
                    module.bias,
                    x.dtype,
                )
            return out.reshape(*x.shape[:-1], out_f)

        with torch.no_grad():
            w = self._qdata(module).to(x.dtype) * self._scales(module).to(x.dtype)
        return F.linear(x, w, module.bias)
