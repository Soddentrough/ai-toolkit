import { NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { defaultJobConfig, migrateJobConfig } from '@/app/jobs/new/jobConfig';
import { objectCopy } from '@/utils/basic';

const PRESETS_SETTINGS_KEY = 'JOB_PRESETS';

export interface JobPreset {
  id: string;
  name: string;
  description?: string;
  builtIn?: boolean;
  config: any;
  updatedAt?: string;
}

function getBuiltInPresets(): JobPreset[] {
  // 1. Standard LoRA (default)
  const standardPreset = objectCopy(migrateJobConfig(objectCopy(defaultJobConfig)));

  // 2. Z-Image Turbo w/ Training Adapter (BF16 DiT + convrot8 TE)
  const zimageTurboPreset = objectCopy(migrateJobConfig(objectCopy(defaultJobConfig)));
  zimageTurboPreset.config.name = 'zimage_turbo_lora_v1';
  zimageTurboPreset.config.process[0].model = {
    name_or_path: 'Tongyi-MAI/Z-Image-Turbo',
    arch: 'zimage:turbo',
    quantize: false,
    qtype: 'convrot8',
    quantize_te: true,
    qtype_te: 'convrot8',
    low_vram: false,
    model_kwargs: {},
    assistant_lora_path: 'ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors',
    compile: false,
  };
  if (zimageTurboPreset.config.process[0].network) {
    zimageTurboPreset.config.process[0].network.linear = 16;
    zimageTurboPreset.config.process[0].network.linear_alpha = 16;
    zimageTurboPreset.config.process[0].network.conv = 0;
    zimageTurboPreset.config.process[0].network.conv_alpha = 0;
  }
  zimageTurboPreset.config.process[0].train.optimizer = 'adamw';
  zimageTurboPreset.config.process[0].train.lr = 0.0001;
  zimageTurboPreset.config.process[0].train.steps = 2500;
  zimageTurboPreset.config.process[0].train.timestep_type = 'weighted';
  zimageTurboPreset.config.process[0].train.gradient_checkpointing = true;
  zimageTurboPreset.config.process[0].train.cache_text_embeddings = true;
  zimageTurboPreset.config.process[0].train.skip_first_sample = true;
  zimageTurboPreset.config.process[0].train.dtype = 'bf16';
  zimageTurboPreset.config.process[0].save.dtype = 'bf16';
  zimageTurboPreset.config.process[0].save.save_every = 250;
  zimageTurboPreset.config.process[0].sample.sample_every = 250;
  zimageTurboPreset.config.process[0].sample.sample_steps = 9;
  zimageTurboPreset.config.process[0].sample.guidance_scale = 1.0;
  zimageTurboPreset.config.process[0].datasets[0].cache_latents_to_disk = true;
  zimageTurboPreset.config.process[0].datasets[0].resolution = [1024];

  // 3. Z-Image De-Turbo (BF16 DiT + convrot8 TE)
  const zimageDeturboPreset = objectCopy(zimageTurboPreset);
  zimageDeturboPreset.config.name = 'zimage_deturbo_lora_v1';
  zimageDeturboPreset.config.process[0].model = {
    name_or_path: 'ostris/Z-Image-De-Turbo',
    extras_name_or_path: 'Tongyi-MAI/Z-Image-Turbo',
    arch: 'zimage:deturbo',
    quantize: false,
    qtype: 'convrot8',
    quantize_te: true,
    qtype_te: 'convrot8',
    low_vram: false,
    model_kwargs: {},
    compile: false,
  };
  zimageDeturboPreset.config.process[0].sample.sample_steps = 25;
  zimageDeturboPreset.config.process[0].sample.guidance_scale = 3.0;

  // 4. Z-Image Base (BF16 DiT + convrot8 TE)
  const zimageBasePreset = objectCopy(zimageTurboPreset);
  zimageBasePreset.config.name = 'zimage_base_lora_v1';
  zimageBasePreset.config.process[0].model = {
    name_or_path: 'Tongyi-MAI/Z-Image',
    arch: 'zimage',
    quantize: false,
    qtype: 'convrot8',
    quantize_te: true,
    qtype_te: 'convrot8',
    low_vram: false,
    model_kwargs: {},
    compile: false,
  };
  zimageBasePreset.config.process[0].sample.sample_steps = 30;
  zimageBasePreset.config.process[0].sample.guidance_scale = 4.0;

  // 5. FLUX.3 Image Klein (convrot8, Fast 32GB)
  const flux3KleinPreset = objectCopy(zimageTurboPreset);
  flux3KleinPreset.config.name = 'flux3_klein_lora_v1';
  flux3KleinPreset.config.process[0].model = {
    name_or_path: 'black-forest-labs/flux-3-image-klein-base',
    arch: 'flux3',
    quantize: true,
    qtype: 'convrot8',
    quantize_te: true,
    qtype_te: 'convrot8',
    low_vram: false,
    model_kwargs: { match_target_res: true },
    compile: false,
  };
  flux3KleinPreset.config.process[0].train.timestep_type = 'shift';
  flux3KleinPreset.config.process[0].train.gradient_checkpointing = false;
  flux3KleinPreset.config.process[0].sample.sample_steps = 28;
  flux3KleinPreset.config.process[0].sample.guidance_scale = 3.5;

  // 6. Qwen-Image-2.1 Turbo (FP8 W8A8)
  const qwen21TurboFp8Preset = objectCopy(zimageTurboPreset);
  qwen21TurboFp8Preset.config.name = 'qwen_image_21_turbo_fp8_v1';
  qwen21TurboFp8Preset.config.process[0].model = {
    name_or_path: 'models/diffusion_models/Qwen-Image-2.1-Turbo-FP8.safetensors',
    arch: 'qwen_image_2:turbo',
    quantize: true,
    qtype: 'fp8_rowwise',
    quantize_te: true,
    qtype_te: 'fp8_rowwise',
    low_vram: false,
    assistant_lora_path: 'ostris/qwen_image_2_turbo_training_adapter/qwen_image_2_turbo_training_adapter_v1.safetensors',
    model_kwargs: { turbo: true, rgba: false },
    compile: false,
  };
  qwen21TurboFp8Preset.config.process[0].train.timestep_type = 'shift';
  qwen21TurboFp8Preset.config.process[0].train.gradient_checkpointing = true;
  qwen21TurboFp8Preset.config.process[0].sample.sample_steps = 8;
  qwen21TurboFp8Preset.config.process[0].sample.guidance_scale = 1.0;

  // 7. Qwen-Image-2.1 Base (FP8 W8A8)
  const qwen21BaseFp8Preset = objectCopy(qwen21TurboFp8Preset);
  qwen21BaseFp8Preset.config.name = 'qwen_image_21_base_fp8_v1';
  qwen21BaseFp8Preset.config.process[0].model = {
    name_or_path: 'Comfy-Org/Qwen-Image-2.1',
    arch: 'qwen_image_2',
    quantize: true,
    qtype: 'fp8_rowwise',
    quantize_te: true,
    qtype_te: 'fp8_rowwise',
    low_vram: false,
    model_kwargs: { rgba: false },
    compile: false,
  };
  qwen21BaseFp8Preset.config.process[0].sample.sample_steps = 30;
  qwen21BaseFp8Preset.config.process[0].sample.guidance_scale = 3.0;

  return [
    {
      id: 'builtin_zimage_turbo_bf16',
      name: 'Z-Image Turbo w/ Adapter (BF16)',
      description: 'Tongyi-MAI/Z-Image-Turbo with training adapter in native BF16 + convrot8 TE (~18 GB VRAM, 9 sample steps, CFG 1.0)',
      builtIn: true,
      config: zimageTurboPreset,
    },
    {
      id: 'builtin_zimage_deturbo_bf16',
      name: 'Z-Image De-Turbo (BF16)',
      description: 'ostris/Z-Image-De-Turbo in native BF16 + convrot8 TE (AdamW, cached latents & TE, 25 sample steps)',
      builtIn: true,
      config: zimageDeturboPreset,
    },
    {
      id: 'builtin_zimage_base_bf16',
      name: 'Z-Image Base (BF16)',
      description: 'Tongyi-MAI/Z-Image Base in native BF16 + convrot8 TE (AdamW, cached latents & TE)',
      builtIn: true,
      config: zimageBasePreset,
    },
    {
      id: 'builtin_flux3_klein_convrot8',
      name: 'FLUX.3 Image Klein (convrot8, Fast 32GB)',
      description: 'FLUX.3 Image Klein 8-bit convrot with grad checkpointing off (~27.5 GB VRAM, ~0.63 s/it on 32 GB)',
      builtIn: true,
      config: flux3KleinPreset,
    },
    {
      id: 'builtin_qwen_image_21_turbo_fp8',
      name: 'Qwen-Image-2.1 Turbo (FP8 W8A8)',
      description: 'Qwen-Image-2.1 Turbo native FP8 rowwise W8A8 + adapter (~21.5 GB VRAM, ~0.83 s/it steady, 8 sample steps)',
      builtIn: true,
      config: qwen21TurboFp8Preset,
    },
    {
      id: 'builtin_qwen_image_21_base_fp8',
      name: 'Qwen-Image-2.1 Base (FP8 W8A8)',
      description: 'Qwen-Image-2.1 Base native FP8 rowwise W8A8 (AdamW, grad checkpointing on, 30 sample steps)',
      builtIn: true,
      config: qwen21BaseFp8Preset,
    },
    {
      id: 'builtin_standard_lora',
      name: 'Standard LoRA (Default)',
      description: 'Default AI Toolkit LoRA configuration (Z-Image Turbo BF16 + convrot8 TE, AdamW, cached latents & text embeddings)',
      builtIn: true,
      config: standardPreset,
    },
  ];
}

async function getUserPresets(): Promise<JobPreset[]> {
  const row = await prisma.settings.findFirst({
    where: { key: PRESETS_SETTINGS_KEY },
  });
  if (!row || !row.value) return [];
  try {
    const parsed = JSON.parse(row.value);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function saveUserPresets(presets: JobPreset[]) {
  const value = JSON.stringify(presets);
  await prisma.settings.upsert({
    where: { key: PRESETS_SETTINGS_KEY },
    update: { value },
    create: { key: PRESETS_SETTINGS_KEY, value },
  });
}

export async function GET() {
  try {
    const userPresets = await getUserPresets();
    const builtInPresets = getBuiltInPresets();
    return NextResponse.json({
      presets: [...userPresets, ...builtInPresets],
    });
  } catch (error) {
    console.error('Error loading presets:', error);
    return NextResponse.json({ error: 'Failed to load presets' }, { status: 500 });
  }
}

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const { name, description, config, id } = body;
    if (!name || typeof name !== 'string' || !config) {
      return NextResponse.json({ error: 'Preset name and config are required' }, { status: 400 });
    }

    const userPresets = await getUserPresets();
    const trimmedName = name.trim();
    const now = new Date().toISOString();

    const existingIdx = userPresets.findIndex(
      p => (id && p.id === id) || p.name.toLowerCase() === trimmedName.toLowerCase(),
    );

    const newPreset: JobPreset = {
      id: existingIdx >= 0 ? userPresets[existingIdx].id : `preset_${Date.now()}`,
      name: trimmedName,
      description: description?.trim() || '',
      builtIn: false,
      config,
      updatedAt: now,
    };

    if (existingIdx >= 0) {
      userPresets[existingIdx] = newPreset;
    } else {
      userPresets.unshift(newPreset);
    }

    await saveUserPresets(userPresets);
    return NextResponse.json({
      preset: newPreset,
      presets: [...userPresets, ...getBuiltInPresets()],
    });
  } catch (error) {
    console.error('Error saving preset:', error);
    return NextResponse.json({ error: 'Failed to save preset' }, { status: 500 });
  }
}

export async function DELETE(request: Request) {
  try {
    const { searchParams } = new URL(request.url);
    const id = searchParams.get('id');
    if (!id) {
      return NextResponse.json({ error: 'Preset id is required' }, { status: 400 });
    }

    const userPresets = await getUserPresets();
    const filtered = userPresets.filter(p => p.id !== id);
    await saveUserPresets(filtered);

    return NextResponse.json({
      presets: [...filtered, ...getBuiltInPresets()],
    });
  } catch (error) {
    console.error('Error deleting preset:', error);
    return NextResponse.json({ error: 'Failed to delete preset' }, { status: 500 });
  }
}
