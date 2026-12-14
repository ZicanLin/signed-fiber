"""One payload bit per group of 63 non-overlapping 2 × 2 blocks."""

from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np

from .hashing import hash_bytes
from .images import LOW_SIZE, preprocess
from .signing import PAYLOAD_BYTES, SEED, check_signature, signed_payload, transaction_context

PAYLOAD_BITS = 8 * PAYLOAD_BYTES
SLOTS_PER_BIT = 63
PATTERN = np.array([[1, -1], [-1, 1]], dtype=np.int16)
Slot = tuple[int, int, int]  # row, column, channel


@dataclass(frozen=True)
class EncodeStats:
    preprocess_calls: int
    already_correct_bits: int
    modified_bits: int
    maximum_trials_for_modified_bit: int
    total_trials: int


def embed(image: np.ndarray, edit_id: str) -> np.ndarray:
    """Sign the editor input and embed the signature in the full-size image."""
    target = preprocess(image)
    payload = signed_payload(target, transaction_context(edit_id))
    signed, _ = _encode(image, payload, target)
    return signed


def verify(carrier: np.ndarray, edit_id: str) -> bool:
    try:
        decode_and_verify(carrier, transaction_context(edit_id))
    except ValueError:
        return False
    return True


def decode_and_verify(carrier: np.ndarray, context: bytes) -> bytes:
    target = preprocess(carrier)
    payload = np.packbits(extract_bits(carrier)).tobytes()
    check_signature(payload, target, context)
    return payload


@cache
def ordered_slots(layout: str, stride: int, margin: int) -> tuple[Slot, ...]:
    # Assign channels in raster order before shuffling the blocks.
    axis = range(margin, LOW_SIZE - margin, stride)
    slots = [(2 * y, 2 * x, i % 3) for i, (y, x) in enumerate(product(axis, repeat=2))]

    def rank(slot):
        y, x, c = slot
        return hash_bytes(f"{layout}:{y}:{x}:{c}".encode())

    return tuple(sorted(slots, key=rank))


def candidate_slots(count: int) -> list[Slot]:
    slots = ordered_slots(f"{SEED}:parity-syndrome-v1", stride=2, margin=8)
    if not 0 <= count <= len(slots):
        raise ValueError(f"expected between 0 and {len(slots)} slots")
    return list(slots[:count])


@cache
def layout() -> np.ndarray:
    """layout()[bit, trial] gives the location of one candidate block."""
    slots = candidate_slots(PAYLOAD_BITS * SLOTS_PER_BIT)
    # In each round, every payload bit gets one candidate.
    grid = np.asarray(slots).reshape(SLOTS_PER_BIT, PAYLOAD_BITS, 3).swapaxes(0, 1)
    grid.flags.writeable = False
    return grid


def extract_bits(carrier: np.ndarray) -> np.ndarray:
    y, x, channel = np.moveaxis(layout(), -1, 0)
    a = carrier[y, x, channel].astype(np.int16)
    b = carrier[y, x + 1, channel]
    c = carrier[y + 1, x, channel]
    d = carrier[y + 1, x + 1, channel]

    # Adding either checkerboard changes the diagonal contrast by exactly ±4.
    symbols = ((a + d - b - c) // 4) & 1
    return np.bitwise_xor.reduce(symbols, axis=1).astype(np.uint8)


def checkerboards(block):
    # Clipping would change the contrast by less than four.
    block = block.astype(np.int16)
    for candidate in (block + PATTERN, block - PATTERN):
        if candidate.min() >= 0 and candidate.max() <= 255:
            yield candidate


def _flip(carrier, bit, target):
    trials = 0
    for y, x, channel in layout()[bit]:
        block = carrier[y : y + 2, x : x + 2, channel]
        original = block.copy()
        for candidate in checkerboards(original):
            block[:] = candidate
            trials += 1
            # Lanczos reaches across block boundaries. Earlier flips stay in place.
            if np.array_equal(preprocess(carrier), target):
                return trials
        block[:] = original
    raise RuntimeError(f"no safe parity flip for payload bit {bit}")


def payload_bits(payload: bytes) -> np.ndarray:
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"payload must contain {PAYLOAD_BYTES} bytes")
    return np.unpackbits(np.frombuffer(payload, dtype=np.uint8))


def encode(image: np.ndarray, payload: bytes) -> tuple[np.ndarray, EncodeStats]:
    """Embed a precomputed payload and record the search cost."""
    return _encode(image, payload, preprocess(image))


def _encode(image, payload, target):
    bits = payload_bits(payload)
    carrier = image.copy()

    # Blocks are disjoint, so each mismatched bit needs exactly one accepted flip.
    mismatches = np.flatnonzero(extract_bits(image) != bits)
    trials = []
    for bit in mismatches:
        trials.append(_flip(carrier, bit, target))

    if not np.array_equal(preprocess(carrier), target):
        raise RuntimeError("resized image changed")
    if not np.array_equal(extract_bits(carrier), bits):
        raise RuntimeError("payload parity decoding failed")

    total = sum(trials)
    return carrier, EncodeStats(
        preprocess_calls=total + 2,  # original resize and final check
        already_correct_bits=len(bits) - len(trials),
        modified_bits=len(trials),
        maximum_trials_for_modified_bit=max(trials, default=0),
        total_trials=total,
    )
