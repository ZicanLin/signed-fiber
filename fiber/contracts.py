from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import combinations

import cv2
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from PIL import Image

from . import repetition
from .codec import PATTERN
from .hashing import HASH_NAME, checksums, hash_bytes
from .images import LOW_SIZE, presentation_image, psnr
from .signing import PAYLOAD_BYTES, content_root

CONTRACT_SEED = "PROJECT_PREPROCESSOR_FIBER_COMPILER_GENERALITY_V3_20260727"
SLOT_LAYOUT_ID = f"{CONTRACT_SEED}:{HASH_NAME}-interleaved-slots-v1"
PRIVATE_SEED = hash_bytes(f"{CONTRACT_SEED}:research-ed25519-key".encode("ascii"))


@dataclass(frozen=True)
class EncodeStats:
    accepted_slots: int
    attempted_slots: int
    minimum_repetitions: int
    mean_repetitions: float
    preprocess_calls: int
    compile_mode: str


def _pil_preprocessor(resample: Image.Resampling) -> Callable[[np.ndarray], np.ndarray]:
    def preprocess(array: np.ndarray) -> np.ndarray:
        image = Image.fromarray(array.astype(np.uint8))
        return np.asarray(image.resize((LOW_SIZE, LOW_SIZE), resample), dtype=np.uint8)

    return preprocess


def _opencv_preprocessor(interpolation: int) -> Callable[[np.ndarray], np.ndarray]:
    def preprocess(array: np.ndarray) -> np.ndarray:
        return cv2.resize(
            array.astype(np.uint8), (LOW_SIZE, LOW_SIZE), interpolation=interpolation
        ).astype(np.uint8)

    return preprocess


CONTRACTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "PILLOW_NEAREST_12.0.0": _pil_preprocessor(Image.Resampling.NEAREST),
    "PILLOW_BOX_12.0.0": _pil_preprocessor(Image.Resampling.BOX),
    "PILLOW_BILINEAR_12.0.0": _pil_preprocessor(Image.Resampling.BILINEAR),
    "PILLOW_BICUBIC_12.0.0": _pil_preprocessor(Image.Resampling.BICUBIC),
    "PILLOW_LANCZOS_12.0.0": _pil_preprocessor(Image.Resampling.LANCZOS),
    "OPENCV_AREA_4.10.0": _opencv_preprocessor(cv2.INTER_AREA),
    "OPENCV_LINEAR_4.10.0": _opencv_preprocessor(cv2.INTER_LINEAR),
    "OPENCV_CUBIC_4.10.0": _opencv_preprocessor(cv2.INTER_CUBIC),
    "OPENCV_LANCZOS4_4.10.0": _opencv_preprocessor(cv2.INTER_LANCZOS4),
}

REGISTERED_PATTERNS = {
    "PILLOW_NEAREST_12.0.0": "pair_0_1",
    "PILLOW_BOX_12.0.0": "checker",
    "PILLOW_BILINEAR_12.0.0": "checker",
    "PILLOW_BICUBIC_12.0.0": "checker",
    "PILLOW_LANCZOS_12.0.0": "checker",
    "OPENCV_AREA_4.10.0": "checker",
    "OPENCV_LINEAR_4.10.0": "checker",
    "OPENCV_CUBIC_4.10.0": "checker",
    "OPENCV_LANCZOS4_4.10.0": "checker",
}


def _pattern_bank() -> dict[str, np.ndarray]:
    patterns: dict[str, np.ndarray] = {
        "checker": PATTERN,
        "horizontal": np.array([[1, 1], [-1, -1]], dtype=np.int16),
        "vertical": np.array([[1, -1], [1, -1]], dtype=np.int16),
    }
    coordinates = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for first, second in combinations(range(4), 2):
        pattern = np.zeros((2, 2), dtype=np.int16)
        pattern[coordinates[first]] = 1
        pattern[coordinates[second]] = -1
        patterns[f"pair_{first}_{second}"] = pattern
    return patterns


PATTERNS = _pattern_bank()


def private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(PRIVATE_SEED)


def public_key_bytes() -> bytes:
    return private_key().public_key().public_bytes_raw()


def binding_digest(contract_id: str, preprocessed: np.ndarray) -> bytes:
    return hash_bytes(
        b"preprocessor-fiber-binding-v1" + contract_id.encode("ascii") + content_root(preprocessed)
    )


def signed_payload(contract_id: str, preprocessed: np.ndarray) -> bytes:
    binding = binding_digest(contract_id, preprocessed)
    payload = binding + private_key().sign(binding)
    if len(payload) != PAYLOAD_BYTES:
        raise RuntimeError("unexpected signed payload length")
    return payload


def encode(
    control: np.ndarray,
    payload: bytes,
    contract_id: str,
    pattern_id: str,
    allow_fallback: bool = True,
) -> tuple[np.ndarray, EncodeStats]:
    preprocess = CONTRACTS[contract_id]
    target = preprocess(control)
    pattern = PATTERNS[pattern_id]

    def accept(carrier):
        return np.array_equal(preprocess(carrier), target)

    # A single resize often suffices to test all the symbols together.
    carrier, counts, _ = repetition.write(control, payload, SLOT_LAYOUT_ID, pattern)
    mode = "bulk"
    calls = 2
    if not accept(carrier):
        if not allow_fallback:
            raise RuntimeError("bulk carrier basis is not exact")
        mode = "sequential-fallback"
        carrier, counts, trials = repetition.write(
            control, payload, SLOT_LAYOUT_ID, pattern, accept=accept
        )
        calls += trials

    if not accept(carrier):
        raise RuntimeError("registered preprocessing equality was lost")
    if not counts.all():
        raise RuntimeError("at least one payload bit has no accepted slot")
    return carrier, EncodeStats(
        accepted_slots=int(counts.sum()),
        attempted_slots=len(repetition.slots(SLOT_LAYOUT_ID)),
        minimum_repetitions=int(counts.min()),
        mean_repetitions=float(counts.mean()),
        preprocess_calls=calls + 1,
        compile_mode=mode,
    )


def extract_bits(carrier: np.ndarray, pattern_id: str) -> tuple[np.ndarray, np.ndarray]:
    return repetition.read(carrier, SLOT_LAYOUT_ID, PATTERNS[pattern_id])


def decode_and_verify(
    carrier: np.ndarray, contract_id: str, pattern_id: str
) -> tuple[bytes, np.ndarray]:
    bits, counts = extract_bits(carrier, pattern_id)
    payload = np.packbits(bits).tobytes()
    binding = payload[:32]
    signature = payload[32:]
    expected = binding_digest(contract_id, CONTRACTS[contract_id](carrier))
    if binding != expected:
        raise ValueError("contract-content binding mismatch")
    public = Ed25519PublicKey.from_public_bytes(public_key_bytes())
    try:
        public.verify(signature, binding)
    except InvalidSignature as error:
        raise ValueError("signature verification failed") from error
    return payload, counts


def synthetic_control() -> np.ndarray:
    y, x = np.mgrid[0:LOW_SIZE, 0:LOW_SIZE]
    low = np.stack(
        [
            48 + (x * 127 // (LOW_SIZE - 1)),
            52 + (y * 119 // (LOW_SIZE - 1)),
            64 + ((x + y) * 95 // (2 * LOW_SIZE - 2)),
        ],
        axis=-1,
    ).astype(np.uint8)
    return presentation_image(low)


def qualify_contract(contract_id: str) -> dict[str, object]:
    control = synthetic_control()
    preprocess = CONTRACTS[contract_id]
    payload = signed_payload(contract_id, preprocess(control))
    pattern_id = REGISTERED_PATTERNS[contract_id]
    carrier, stats = encode(control, payload, contract_id, pattern_id, allow_fallback=True)
    decoded, counts = decode_and_verify(carrier, contract_id, pattern_id)
    wrong_contract = next(value for value in CONTRACTS if value != contract_id)
    wrong_rejected = False
    try:
        decode_and_verify(carrier, wrong_contract, pattern_id)
    except ValueError:
        wrong_rejected = True
    if decoded != payload or not wrong_rejected:
        raise RuntimeError("verification control failed")
    return {
        "contract_id": contract_id,
        "pattern_id": pattern_id,
        "stats": asdict(stats),
        "carrier_psnr": psnr(control, carrier),
        "carrier_nonexact": not np.array_equal(control, carrier),
        "preprocess_exact": np.array_equal(preprocess(control), preprocess(carrier)),
        "wrong_contract_rejected": wrong_rejected,
        "minimum_decoded_repetitions": int(counts.min()),
        **checksums(payload=payload),
    }
