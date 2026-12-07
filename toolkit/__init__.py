import importlib
import logging


def force_hf_hub_progress_bars():
    hf_tqdm = importlib.import_module('huggingface_hub.utils.tqdm')

    original_is_tqdm_disabled = hf_tqdm.is_tqdm_disabled
    if getattr(original_is_tqdm_disabled, '_aitk_forced_progress', False):
        return

    def is_tqdm_disabled(log_level):
        disabled = original_is_tqdm_disabled(log_level)
        # UI jobs log to files, so stderr is not a TTY. Keep HF download bars
        # visible while preserving normal carriage-return progress updates.
        if disabled is None and log_level != logging.NOTSET:
            return False
        return disabled

    is_tqdm_disabled._aitk_forced_progress = True
    hf_tqdm.is_tqdm_disabled = is_tqdm_disabled


def ensure_torch_jit_compat():
    """PyTorch 2.17+ removed torch.jit.script/script_method; provide a no-op
    pass-through decorator so third-party packages (e.g. kornia, flash_attn)
    that still decorate eager Python functions with @torch.jit.script import cleanly."""
    try:
        import torch
    except ImportError:
        return

    if hasattr(torch, "jit"):
        def _noop_jit_script(obj=None, *args, **kwargs):
            if obj is None:
                return lambda fn: fn
            return obj

        if not hasattr(torch.jit, "script"):
            torch.jit.script = _noop_jit_script
        if not hasattr(torch.jit, "script_method"):
            torch.jit.script_method = _noop_jit_script


force_hf_hub_progress_bars()
ensure_torch_jit_compat()
