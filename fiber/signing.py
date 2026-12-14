"""The first 32 bytes bind the editor input to an edit. The next 64 sign that digest."""

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .hashing import hash_bytes

# Public research fixture. The original seed also fixes the block permutation.
SEED = "PROJECT_CONTENT_ADAPTIVE_FIBER_SCALE_AUDIT_V2_20260727"
_key = Ed25519PrivateKey.from_private_bytes(hash_bytes(f"{SEED}:research-ed25519-key".encode()))
_public_key = _key.public_key()
PAYLOAD_BYTES = 96


def transaction_context(edit_id: str) -> bytes:
    return hash_bytes(b"content-adaptive-syndrome-context-v1" + edit_id.encode())


def content_root(pixels: np.ndarray) -> bytes:
    return hash_bytes(pixels.tobytes())


def binding_digest(pixels: np.ndarray, context: bytes) -> bytes:
    if len(context) != 32:
        raise ValueError("context must contain 32 bytes")
    return hash_bytes(b"content-adaptive-syndrome-binding-v1" + content_root(pixels) + context)


def signed_payload(pixels: np.ndarray, context: bytes) -> bytes:
    digest = binding_digest(pixels, context)
    return digest + _key.sign(digest)


def check_signature(payload: bytes, pixels: np.ndarray, context: bytes) -> None:
    digest = payload[:32]
    if digest != binding_digest(pixels, context):
        raise ValueError("content-context binding mismatch")
    try:
        _public_key.verify(payload[32:], digest)
    except InvalidSignature as error:
        raise ValueError("signature verification failed") from error
