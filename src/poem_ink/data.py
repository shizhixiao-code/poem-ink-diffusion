from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_metadata(path: str | Path) -> pd.DataFrame:
    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)
    suffix = metadata_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(metadata_path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(metadata_path)
    raise ValueError(f"Unsupported metadata format: {suffix}. Use .csv or .parquet")


def find_column(columns: list[str], preferred: str | None, candidates: list[str]) -> str:
    if preferred:
        if preferred not in columns:
            raise ValueError(f"Column '{preferred}' not found. Available columns: {columns}")
        return preferred
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(f"None of candidate columns {candidates} found. Available columns: {columns}")


def preprocess_image(
    path: str | Path,
    resolution: int,
    center_crop: bool = True,
    random_flip: bool = False,
) -> torch.Tensor:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image).convert("RGB")

    if center_crop:
        side = min(image.width, image.height)
        left = (image.width - side) // 2
        top = (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))

    image = image.resize((resolution, resolution), Image.Resampling.BICUBIC)
    if random_flip and random.random() < 0.5:
        image = ImageOps.mirror(image)

    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return tensor


class PoemImageDataset(Dataset[dict[str, Any]]):
    """Dataset for image-caption pairs stored as jpg+csv or parquet metadata."""

    def __init__(
        self,
        metadata_path: str | Path,
        tokenizer: Any,
        image_root: str | Path | None = None,
        image_column: str | None = None,
        caption_column: str | None = None,
        resolution: int = 512,
        center_crop: bool = True,
        random_flip: bool = False,
        max_token_length: int | None = None,
    ) -> None:
        self.metadata_path = Path(metadata_path)
        self.image_root = Path(image_root) if image_root else self.metadata_path.parent
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.center_crop = center_crop
        self.random_flip = random_flip
        self.max_token_length = max_token_length or tokenizer.model_max_length

        frame = load_metadata(self.metadata_path)
        columns = list(frame.columns)
        self.image_column = find_column(columns, image_column, ["image", "image_path", "file_name", "path"])
        self.caption_column = find_column(columns, caption_column, ["caption", "text", "prompt", "poem"])
        self.rows = frame[[self.image_column, self.caption_column]].dropna().to_dict("records")
        if not self.rows:
            raise ValueError(f"No valid rows found in {self.metadata_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = Path(str(row[self.image_column]))
        if not image_path.is_absolute():
            image_path = self.image_root / image_path
        caption = str(row[self.caption_column])

        tokenized = self.tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=self.max_token_length,
            return_tensors="pt",
        )
        return {
            "pixel_values": preprocess_image(image_path, self.resolution, self.center_crop, self.random_flip),
            "input_ids": tokenized.input_ids[0],
            "caption": caption,
            "image_path": str(image_path),
        }


class DreamBoothImageDataset(Dataset[dict[str, Any]]):
    """Small-subject LoRA dataset with one fixed instance prompt."""

    def __init__(
        self,
        instance_data_dir: str | Path,
        instance_prompt: str,
        tokenizer: Any,
        repeats: int = 20,
        resolution: int = 512,
        center_crop: bool = True,
        random_flip: bool = False,
        max_token_length: int | None = None,
    ) -> None:
        self.instance_data_dir = Path(instance_data_dir)
        self.instance_prompt = instance_prompt
        self.tokenizer = tokenizer
        self.repeats = max(1, int(repeats))
        self.resolution = resolution
        self.center_crop = center_crop
        self.random_flip = random_flip
        self.max_token_length = max_token_length or tokenizer.model_max_length
        self.image_paths = sorted(
            path for path in self.instance_data_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise ValueError(f"No images found in {self.instance_data_dir}")

    def __len__(self) -> int:
        return len(self.image_paths) * self.repeats

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path = self.image_paths[index % len(self.image_paths)]
        tokenized = self.tokenizer(
            self.instance_prompt,
            truncation=True,
            padding="max_length",
            max_length=self.max_token_length,
            return_tensors="pt",
        )
        return {
            "pixel_values": preprocess_image(image_path, self.resolution, self.center_crop, self.random_flip),
            "input_ids": tokenized.input_ids[0],
            "caption": self.instance_prompt,
            "image_path": str(image_path),
        }


def collate_train_batch(examples: list[dict[str, Any]]) -> dict[str, Any]:
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    input_ids = torch.stack([example["input_ids"] for example in examples])
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "captions": [example["caption"] for example in examples],
        "image_paths": [example["image_path"] for example in examples],
    }


def build_dataset_from_config(config: dict[str, Any], tokenizer: Any) -> Dataset[dict[str, Any]]:
    mode = config.get("mode", "metadata")
    common = {
        "tokenizer": tokenizer,
        "resolution": int(config.get("resolution", 512)),
        "center_crop": bool(config.get("center_crop", True)),
        "random_flip": bool(config.get("random_flip", False)),
    }
    if mode == "metadata":
        return PoemImageDataset(
            metadata_path=config["metadata_path"],
            image_root=config.get("image_root"),
            image_column=config.get("image_column"),
            caption_column=config.get("caption_column"),
            **common,
        )
    if mode == "dreambooth":
        return DreamBoothImageDataset(
            instance_data_dir=config["instance_data_dir"],
            instance_prompt=config["instance_prompt"],
            repeats=int(config.get("repeats", 20)),
            **common,
        )
    raise ValueError(f"Unknown dataset mode: {mode}")
