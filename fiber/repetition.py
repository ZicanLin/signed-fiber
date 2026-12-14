"""Repeated symbols for the presentation images in the contract and history tests."""

from functools import cache

import numpy as np

from .codec import PAYLOAD_BITS, ordered_slots, payload_bits
from .images import HIGH_SIZE

REPETITIONS = 12


@cache
def slots(layout_id):
    order = ordered_slots(layout_id, stride=3, margin=8)
    return order[: PAYLOAD_BITS * REPETITIONS]


def write(image, payload, layout_id, pattern, *, accept=None):
    """With no acceptance test, put down all the symbols in a single pass."""
    if image.shape != (HIGH_SIZE, HIGH_SIZE, 3):
        raise ValueError("control must be 1024x1024 RGB")
    bits = payload_bits(payload)
    carrier = image.copy()
    counts = np.zeros(len(bits), dtype=np.int64)
    active = pattern != 0
    trials = 0
    for i, (y, x, c) in enumerate(slots(layout_id)):
        bit = i % len(bits)
        block = carrier[y : y + 2, x : x + 2, c]
        values = block[active]
        if values.min() < 2 or values.max() > 253:
            continue

        # Slots never overlap, so the input still holds the old block.
        original = image[y : y + 2, x : x + 2, c]
        block[:] = original + (pattern if bits[bit] else -pattern)
        trials += 1
        if accept is None or accept(carrier):
            counts[bit] += 1
        else:
            block[:] = original
    return carrier, counts, trials


def read(carrier, layout_id, pattern):
    y, x, c = np.asarray(slots(layout_id)).T
    patches = np.stack([carrier[y + dy, x + dx, c] for dy, dx in np.ndindex(2, 2)], axis=1)
    scores = (patches @ pattern.ravel()).reshape(REPETITIONS, PAYLOAD_BITS)

    # Near-zero scores are erasures. A tie between real votes goes to one.
    threshold = np.square(pattern).sum()
    ones = (scores >= threshold).sum(axis=0)
    zeros = (scores <= -threshold).sum(axis=0)
    counts = ones + zeros
    if not counts.all():
        raise ValueError("carrier contains an unrecoverable erasure")
    return (ones >= zeros).astype(np.uint8), counts
