from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from fiber.hashing import hash_bytes

VINE_TEXT = "CausalGate"


def vine_message_bits() -> torch.Tensor:
    if len(VINE_TEXT) > 12:
        raise ValueError("VINE text is too long")
    data = bytearray(VINE_TEXT + " " * (12 - len(VINE_TEXT)), "utf-8")
    packet = "".join(format(value, "08b") for value in data)
    bits = [int(value) for value in packet]
    bits.extend([0, 0, 0, 0])
    if len(bits) != 100:
        raise RuntimeError("VINE message must contain 100 bits")
    return torch.tensor(bits, dtype=torch.float32).unsqueeze(0)


def robust_message_bits(project_id: str, split: str, family: str, sample_id: str) -> torch.Tensor:
    digest = hash_bytes(f"{project_id}:{split}:{family}:{sample_id}".encode())
    bits = "".join(f"{value:08b}" for value in digest)[:64]
    return torch.tensor([int(value) for value in bits], dtype=torch.float32).unsqueeze(0)


def load_vine_encoder(repository: Path, model_path: Path, device: torch.device) -> Any:
    sys.path.insert(0, str(repository))
    from vine.src.vine_turbo import VINE_Turbo

    model = VINE_Turbo.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def vine_encode(
    model: Any, image: Image.Image, message: torch.Tensor, device: torch.device
) -> Image.Image:
    input_image = image.convert("RGB")
    if input_image.size != (512, 512):
        raise ValueError("VINE audit expects 512 x 512 input")
    resize_256 = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ]
    )
    resize_512 = transforms.Resize(
        input_image.size, interpolation=transforms.InterpolationMode.BICUBIC
    )
    resized = 2.0 * resize_256(input_image) - 1.0
    original = 2.0 * transforms.ToTensor()(input_image).unsqueeze(0).to(device) - 1.0
    resized = resized.unsqueeze(0).to(device)
    encoded_256 = model(resized, message.to(device))
    residual_512 = resize_512(encoded_256 - resized)
    encoded = torch.clamp((residual_512 + original) * 0.5 + 0.5, min=0.0, max=1.0)
    return transforms.ToPILImage()(encoded[0].cpu())


def load_vine_decoder(repository: Path, model_path: Path, device: torch.device) -> Any:
    sys.path.insert(0, str(repository))
    from vine.src.stega_encoder_decoder import CustomConvNeXt

    model = CustomConvNeXt.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def vine_decode(
    model: Any, image: Image.Image, message: torch.Tensor, device: torch.device
) -> tuple[float, list[int]]:
    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ]
    )
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    predicted = model(tensor)[0].detach().cpu().numpy()
    predicted_bits = np.round(predicted).astype(int).tolist()
    expected_bits = message[0].detach().cpu().numpy().astype(int).tolist()
    accuracy = sum(
        left == right for left, right in zip(expected_bits, predicted_bits, strict=True)
    ) / len(expected_bits)
    return float(accuracy), predicted_bits


def load_robust_wide(repository: Path, checkpoint: Path, device: torch.device) -> Any:
    sys.path.insert(0, str(repository))
    from inference import load_wm_model

    model, message_length = load_wm_model(
        ckpt_dir=str(resolve_robust_checkpoint_directory(checkpoint))
    )
    if int(message_length) != 64:
        raise RuntimeError("Robust-Wide message length is not 64")
    model.to(device)
    model.eval()
    return model


def resolve_robust_checkpoint_directory(checkpoint: Path) -> Path:
    required = ("wm_model_config.yaml", "wm_model.ckpt")
    candidates = (checkpoint, checkpoint / "checkpoints")
    matches = [
        candidate
        for candidate in candidates
        if all((candidate / name).is_file() for name in required)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "Robust-Wide checkpoint layout must contain exactly one "
            "directory with wm_model_config.yaml and wm_model.ckpt"
        )
    return matches[0]


def robust_transform(image: Image.Image) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(512),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    return transform(image.convert("RGB"))


@torch.no_grad()
def robust_encode(
    model: Any, image: Image.Image, message: torch.Tensor, device: torch.device
) -> Image.Image:
    tensor = robust_transform(image).unsqueeze(0).to(device)
    encoded = model.encoder(tensor, message.to(device))
    encoded = torch.clamp((encoded[0] + 1.0) / 2.0, min=0.0, max=1.0)
    array = (255.0 * encoded.permute(1, 2, 0).detach().cpu().numpy()).astype(np.uint8)
    return Image.fromarray(array)


@torch.no_grad()
def robust_decode(
    model: Any, image: Image.Image, message: torch.Tensor, device: torch.device
) -> tuple[float, list[int]]:
    tensor = robust_transform(image).unsqueeze(0).to(device)
    decoded = model.decoder(tensor)[0].detach().cpu()
    predicted = decoded.gt(0.5).to(torch.int64).tolist()
    expected = message[0].detach().cpu().gt(0.5).to(torch.int64).tolist()
    accuracy = sum(left == right for left, right in zip(expected, predicted, strict=True)) / len(
        expected
    )
    return float(accuracy), predicted


def release_model(model: Any) -> None:
    if hasattr(model, "to"):
        model.to("cpu")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
