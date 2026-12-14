"""Digests shared by the signature, slot order and experiment records."""

import hashlib
from pathlib import Path

import numpy as np

_HASH = hashlib.sha256
HASH_NAME = _HASH().name


def hash_bytes(data: bytes) -> bytes:
    return _HASH(data).digest()


def seed_from(label: str) -> int:
    return int.from_bytes(hash_bytes(label.encode())[:4], "big")


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, _HASH).hexdigest()


def hash_key(name: str) -> str:
    return f"{name}_{HASH_NAME}"


def checksums(**items: Path | bytes | np.ndarray) -> dict[str, str]:
    """Keep the algorithm suffix and column order of the original CSV and JSON files."""
    fields = {}
    for name, item in items.items():
        if isinstance(item, Path):
            value = hash_file(item)
        else:
            data = item.tobytes() if isinstance(item, np.ndarray) else item
            value = hash_bytes(data).hex()
        fields[hash_key(name)] = value
    return fields
