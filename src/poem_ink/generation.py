from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from poem_ink.prompts import PoemPromptBuilder
from poem_ink.utils import dtype_from_name, ensure_dir, set_seed, write_json


def load_pipeline(
    model_id: str,
    dtype: str = "auto",
    device: str = "auto",
    lora_path: str | None = None,
    lora_scale: float = 1.0,
    scheduler: str | None = None,
    enable_xformers: bool = False,
    attention_slicing: bool = False,
    vae_slicing: bool = False,
    cpu_offload: bool = False,
    disable_safety_checker: bool = False,
):
    from diffusers import StableDiffusionPipeline

    torch_dtype = dtype_from_name(dtype)
    kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
    if disable_safety_checker:
        kwargs.update({"safety_checker": None, "requires_safety_checker": False})

    pipe = StableDiffusionPipeline.from_pretrained(model_id, **kwargs)
    if scheduler:
        pipe.scheduler = build_scheduler(pipe.scheduler, scheduler)
    if lora_path:
        lora_source = Path(lora_path)
        if lora_source.is_dir():
            for weight_name in ("pytorch_lora_weights.safetensors", "adapter_model.safetensors"):
                if (lora_source / weight_name).exists():
                    pipe.load_lora_weights(str(lora_source), weight_name=weight_name)
                    break
            else:
                pipe.load_lora_weights(str(lora_source))
        else:
            pipe.load_lora_weights(str(lora_source))
        pipe.fuse_lora(lora_scale=lora_scale)

    if enable_xformers:
        pipe.enable_xformers_memory_efficient_attention()
    if attention_slicing:
        pipe.enable_attention_slicing()
    if vae_slicing:
        pipe.enable_vae_slicing()

    if cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        if device == "auto":
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            target_device = device
        pipe = pipe.to(target_device)

    return pipe


def build_scheduler(current_scheduler, name: str):
    normalized = name.lower().replace("_", "-")
    if normalized in {"default", "none"}:
        return current_scheduler
    if normalized in {"dpm", "dpm++", "dpmsolver", "dpm-solver", "dpm-solver++", "dpm-karras"}:
        from diffusers import DPMSolverMultistepScheduler

        return DPMSolverMultistepScheduler.from_config(
            current_scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
    if normalized in {"euler", "euler-discrete"}:
        from diffusers import EulerDiscreteScheduler

        return EulerDiscreteScheduler.from_config(current_scheduler.config)
    if normalized in {"euler-a", "euler-ancestral"}:
        from diffusers import EulerAncestralDiscreteScheduler

        return EulerAncestralDiscreteScheduler.from_config(current_scheduler.config)
    if normalized in {"ddim"}:
        from diffusers import DDIMScheduler

        return DDIMScheduler.from_config(current_scheduler.config)
    raise ValueError(f"Unsupported scheduler: {name}")


def generate_from_poem(
    poem: str,
    output_dir: str | Path,
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    title: str | None = None,
    style_preset: str = "ink",
    extra_style: str | None = None,
    negative_prompt: str | None = None,
    lora_path: str | None = None,
    lora_scale: float = 1.0,
    width: int = 512,
    height: int = 512,
    num_images: int = 2,
    num_inference_steps: int = 35,
    guidance_scale: float = 7.5,
    seed: int | None = 42,
    dtype: str = "auto",
    device: str = "auto",
    scheduler: str | None = None,
    enable_xformers: bool = False,
    attention_slicing: bool = False,
    vae_slicing: bool = False,
    cpu_offload: bool = False,
    disable_safety_checker: bool = False,
) -> dict[str, Any]:
    set_seed(seed)
    output = ensure_dir(output_dir)
    builder = PoemPromptBuilder(style_preset=style_preset, extra_style=extra_style, negative_prompt=negative_prompt)
    prompt_result = builder.build(poem, title=title)

    pipe = load_pipeline(
        model_id=model_id,
        dtype=dtype,
        device=device,
        lora_path=lora_path,
        lora_scale=lora_scale,
        scheduler=scheduler,
        enable_xformers=enable_xformers,
        attention_slicing=attention_slicing,
        vae_slicing=vae_slicing,
        cpu_offload=cpu_offload,
        disable_safety_checker=disable_safety_checker,
    )

    generator_device = "cuda" if torch.cuda.is_available() and not cpu_offload else "cpu"
    generators = [
        torch.Generator(device=generator_device).manual_seed((seed or 0) + i) for i in range(num_images)
    ]

    start = time.time()
    result = pipe(
        prompt=prompt_result.prompt,
        negative_prompt=prompt_result.negative_prompt,
        width=width,
        height=height,
        num_images_per_prompt=num_images,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generators,
    )
    elapsed = time.time() - start

    image_paths: list[str] = []
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    for idx, image in enumerate(result.images):
        image_path = output / f"poem_ink_{timestamp}_{idx:02d}.png"
        image.save(image_path)
        image_paths.append(str(image_path))

    metadata = {
        "poem": poem,
        "title": title,
        "prompt": prompt_result.prompt,
        "negative_prompt": prompt_result.negative_prompt,
        "imagery": prompt_result.imagery,
        "mood": prompt_result.mood,
        "model_id": model_id,
        "lora_path": lora_path,
        "lora_scale": lora_scale,
        "width": width,
        "height": height,
        "num_images": num_images,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "scheduler": scheduler,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "image_paths": image_paths,
    }
    write_json(metadata, output / f"metadata_{timestamp}.json")
    return metadata
