from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import repetition
from .codec import PATTERN
from .hashing import HASH_NAME, hash_bytes
from .images import preprocess
from .signing import PAYLOAD_BYTES, content_root

SIGNING_KEY_ID = "PROJECT_PIPELINE_FIBER_CAUSAL_CARRIER_PILOT_20260726"
SLOT_LAYOUT_ID = (
    f"PROJECT_PIPELINE_FIBER_CAUSAL_CARRIER_PILOT_V2_20260727:{HASH_NAME}-interleaved-slots-v2"
)
PRIVATE_SEED = hash_bytes(f"{SIGNING_KEY_ID}:research-ed25519-key".encode("ascii"))


@dataclass(frozen=True)
class EncodeStats:
    accepted_slots: int
    attempted_slots: int
    minimum_repetitions: int
    mean_repetitions: float


def private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(PRIVATE_SEED)


def public_key_bytes() -> bytes:
    return private_key().public_key().public_bytes_raw()


def binding_digest(preprocessed: np.ndarray, history_root: bytes) -> bytes:
    if len(history_root) != 32:
        raise ValueError("history root must contain 32 bytes")
    return hash_bytes(
        b"causally-inert-history-binding-v1" + content_root(preprocessed) + history_root
    )


def signed_payload(preprocessed: np.ndarray, history_root: bytes) -> bytes:
    binding = binding_digest(preprocessed, history_root)
    signature = private_key().sign(binding)
    payload = binding + signature
    if len(payload) != PAYLOAD_BYTES:
        raise RuntimeError("unexpected signed payload length")
    return payload


def encode(control: np.ndarray, payload: bytes) -> tuple[np.ndarray, EncodeStats]:
    target = preprocess(control)

    def accept(carrier):
        return np.array_equal(preprocess(carrier), target)

    carrier, counts, _ = repetition.write(control, payload, SLOT_LAYOUT_ID, PATTERN, accept=accept)
    if not accept(carrier):
        raise RuntimeError("registered preprocessing equality was lost")
    if not counts.all():
        raise RuntimeError("at least one payload bit has no accepted slot")
    return carrier, EncodeStats(
        accepted_slots=int(counts.sum()),
        attempted_slots=len(repetition.slots(SLOT_LAYOUT_ID)),
        minimum_repetitions=int(counts.min()),
        mean_repetitions=float(counts.mean()),
    )


def extract_bits(carrier: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return repetition.read(carrier, SLOT_LAYOUT_ID, PATTERN)


def decode_and_verify(carrier: np.ndarray, history_root: bytes) -> tuple[bytes, np.ndarray]:
    bits, counts = extract_bits(carrier)
    payload = np.packbits(bits).tobytes()
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError("decoded payload length mismatch")
    binding = payload[:32]
    signature = payload[32:]
    expected_binding = binding_digest(preprocess(carrier), history_root)
    if binding != expected_binding:
        raise ValueError("content-history binding mismatch")
    public = Ed25519PublicKey.from_public_bytes(public_key_bytes())
    try:
        public.verify(signature, binding)
    except InvalidSignature as error:
        raise ValueError("signature verification failed") from error
    return payload, counts
