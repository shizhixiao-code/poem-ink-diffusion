from __future__ import annotations

from typing import Iterable

from peft import LoraConfig
from peft.utils import get_peft_model_state_dict


UNET_TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]
TEXT_ENCODER_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj"]


def add_unet_lora(unet, rank: int = 8, alpha: int | None = None, dropout: float = 0.0) -> None:
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha or rank,
        init_lora_weights="gaussian",
        target_modules=UNET_TARGET_MODULES,
        lora_dropout=dropout,
    )
    unet.add_adapter(config)


def add_text_encoder_lora(text_encoder, rank: int = 4, alpha: int | None = None, dropout: float = 0.0) -> None:
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha or rank,
        init_lora_weights="gaussian",
        target_modules=TEXT_ENCODER_TARGET_MODULES,
        lora_dropout=dropout,
    )
    text_encoder.add_adapter(config)


def trainable_parameters(modules: Iterable[object]):
    for module in modules:
        for parameter in module.parameters():
            if parameter.requires_grad:
                yield parameter


def count_trainable_parameters(modules: Iterable[object]) -> tuple[int, int]:
    trainable = 0
    total = 0
    for module in modules:
        for parameter in module.parameters():
            numel = parameter.numel()
            total += numel
            if parameter.requires_grad:
                trainable += numel
    return trainable, total


def lora_state_dict(module):
    return get_peft_model_state_dict(module)
