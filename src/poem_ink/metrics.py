from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from PIL import Image

from poem_ink.utils import choose_device


@torch.no_grad()
def clip_scores(
    image_paths: Iterable[str | Path],
    prompts: Iterable[str],
    model_id: str = "openai/clip-vit-base-patch32",
    device: str = "auto",
) -> list[dict[str, float | str]]:
    from transformers import CLIPModel, CLIPProcessor

    target_device = choose_device(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(target_device)
    model.eval()

    rows: list[dict[str, float | str]] = []
    for image_path, prompt in zip(image_paths, prompts):
        image = Image.open(image_path).convert("RGB")
        inputs = processor(text=[prompt], images=[image], return_tensors="pt", padding=True).to(target_device)
        outputs = model(**inputs)
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        score = (image_embeds * text_embeds).sum(dim=-1).item()
        rows.append({"image_path": str(image_path), "prompt": prompt, "clip_score": float(score)})
    return rows
