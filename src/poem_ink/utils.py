from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def dtype_from_name(name: str | None) -> torch.dtype:
    if name in (None, "auto"):
        return torch.float16 if torch.cuda.is_available() else torch.float32
    table = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if name not in table:
        raise ValueError(f"Unsupported dtype: {name}")
    return table[name]


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json(data: dict[str, Any] | list[Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_contact_sheet(
    image_paths: list[str | Path],
    output_path: str | Path,
    cell_size: int = 256,
    columns: int = 4,
    captions: list[str] | None = None,
) -> Path:
    if not image_paths:
        raise ValueError("image_paths is empty")

    rows = int(np.ceil(len(image_paths) / columns))
    caption_h = 34 if captions else 0
    sheet = Image.new("RGB", (columns * cell_size, rows * (cell_size + caption_h)), "white")
    draw = ImageDraw.Draw(sheet)

    for idx, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
        x = (idx % columns) * cell_size + (cell_size - image.width) // 2
        y = (idx // columns) * (cell_size + caption_h)
        sheet.paste(image, (x, y))
        if captions:
            draw.text(((idx % columns) * cell_size + 6, y + cell_size + 6), captions[idx][:42], fill=(20, 20, 20))

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    return target
