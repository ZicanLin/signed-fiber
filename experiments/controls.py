from __future__ import annotations

import io

import numpy as np
from PIL import Image

from experiments.protocol import RUN_IDS
from fiber import embed, preprocess
from fiber.codec import (
    PAYLOAD_BITS,
    SLOTS_PER_BIT,
    candidate_slots,
    checkerboards,
    decode_and_verify,
)
from fiber.hashing import hash_bytes

RUN_ID = RUN_IDS["causal_stress"]
LOSSLESS = {
    "PNG": dict(format="PNG", optimize=False, compress_level=6),
    "PNG_OPTIMIZED": dict(format="PNG", optimize=True),
    "TIFF": dict(format="TIFF", compression="raw"),
    "WEBP_LOSSLESS": dict(format="WEBP", lossless=True, quality=100),
}
LOSSY = {
    "JPEG_100": dict(format="JPEG", quality=100, subsampling=0, optimize=False),
    "JPEG_95": dict(format="JPEG", quality=95, subsampling=2, optimize=False),
    "WEBP_90": dict(format="WEBP", quality=90, lossless=False),
}


def signed_pair(image: np.ndarray, edit_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Use the same number of unit changes in both copies."""
    signed = embed(image, edit_id)
    # Each accepted checkerboard touches four values in one channel.
    blocks = np.count_nonzero(signed != image) // 4
    return signed, matched_control(image, blocks, edit_id)


def matched_control(image: np.ndarray, blocks: int, sample_id: str) -> np.ndarray:
    """Flip the same number of blocks, without consulting the resize."""
    if blocks == 0:
        return image.copy()

    def rank(slot):
        y, x, c = slot
        key = f"{RUN_ID}:matched-control:{sample_id}:{y}:{x}:{c}"
        return hash_bytes(key.encode())

    result = image.copy()
    slots = candidate_slots(PAYLOAD_BITS * SLOTS_PER_BIT)
    for y, x, c in sorted(slots, key=rank):
        block = result[y : y + 2, x : x + 2, c]
        choices = list(checkerboards(block))
        if not choices:
            continue
        key = f"{RUN_ID}:matched-phase:{sample_id}:{y}:{x}:{c}"
        phase = hash_bytes(key.encode())[0] % len(choices)
        block[:] = choices[phase]
        blocks -= 1
        if blocks == 0:
            return result
    raise RuntimeError("insufficient matched-control slots")


def matched_nonfiber(control: np.ndarray, modified_blocks: int, sample_id: str) -> np.ndarray:
    # RQ2 requires different resized inputs. Never redraw a failed control.
    if not modified_blocks:
        raise ValueError("the matched control needs at least one modified block")
    result = matched_control(control, modified_blocks, sample_id)
    if np.array_equal(preprocess(control), preprocess(result)):
        raise RuntimeError("matched control accidentally remained in fiber")
    return result


def verification_succeeds(carrier: np.ndarray, context: bytes) -> bool:
    try:
        decode_and_verify(carrier, context)
    except ValueError:
        return False
    return True


def roundtrip(carrier: np.ndarray, transport: str) -> np.ndarray:
    options = LOSSLESS[transport] if transport in LOSSLESS else LOSSY[transport]
    buffer = io.BytesIO()
    Image.fromarray(carrier).save(buffer, **options)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8)
