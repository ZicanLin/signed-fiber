from __future__ import annotations

from experiments.protocol import RUN_IDS
from fiber.hashing import hash_bytes

RUN_ID = RUN_IDS["trustmark"]
TRUSTMARK_COMMIT = "0ed40cbe8188f664fd9cbbeacd969807de27440a"
TRUSTMARK_MODEL = "Q"
TRUSTMARK_ECC = "BCH_5"
TRUSTMARK_STRENGTH = 1.0
PAYLOAD_BITS = 61


def payload_for(event_id: str) -> str:
    digest = hash_bytes(f"{RUN_ID}:{event_id}".encode())
    return "".join(f"{value:08b}" for value in digest)[:PAYLOAD_BITS]


def bit_accuracy(expected: str, predicted: object) -> float:
    value = str(predicted)
    matches = sum(index < len(value) and value[index] == bit for index, bit in enumerate(expected))
    return matches / len(expected)
