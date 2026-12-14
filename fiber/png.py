"""The PNG control stores 512 bits in row filter choices and 256 in IDAT lengths."""

import binascii
import struct
import zlib
from io import BytesIO

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from PIL import Image

from .hashing import hash_bytes

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

DOMAIN = b"DECODE-NULL-PROVENANCE-V1\x00"

PRIVATE_SEED = hash_bytes(b"decode-null-ed25519-development-fixture-20260725")


def key_pair() -> tuple[Ed25519PrivateKey, Ed25519PublicKey]:
    private = Ed25519PrivateKey.from_private_bytes(PRIVATE_SEED)
    return private, private.public_key()


def signed_statement(array: np.ndarray, root: bytes) -> bytes:
    if len(root) != 32:
        raise ValueError("transaction root must be 32 bytes")
    return DOMAIN + hash_bytes(array.tobytes()) + root


def signed_certificate(array: np.ndarray, root: bytes, private: Ed25519PrivateKey) -> bytes:
    signature = private.sign(signed_statement(array, root))
    if len(signature) != 64:
        raise RuntimeError("unexpected Ed25519 signature length")
    return root + signature


def verify_certificate(array: np.ndarray, certificate: bytes, public: Ed25519PublicKey) -> bool:
    if len(certificate) != 96:
        return False
    root, signature = certificate[:32], certificate[32:]
    try:
        public.verify(signature, signed_statement(array, root))
        return True
    except InvalidSignature:
        return False


def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    checksum = binascii.crc32(chunk_type)
    checksum = binascii.crc32(data, checksum) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", checksum)


def paeth_predictor(left: np.ndarray, up: np.ndarray, upper_left: np.ndarray) -> np.ndarray:
    estimate = left + up - upper_left
    left_distance = np.abs(estimate - left)
    up_distance = np.abs(estimate - up)
    upper_left_distance = np.abs(estimate - upper_left)
    return np.where(
        (left_distance <= up_distance) & (left_distance <= upper_left_distance),
        left,
        np.where(up_distance <= upper_left_distance, up, upper_left),
    )


def filtered_row(
    row: np.ndarray, previous: np.ndarray, filter_type: int, bytes_per_pixel: int = 3
) -> np.ndarray:
    values = row.astype(np.int16)
    up = previous.astype(np.int16)
    left = np.zeros_like(values)
    upper_left = np.zeros_like(values)
    left[bytes_per_pixel:] = values[:-bytes_per_pixel]
    upper_left[bytes_per_pixel:] = up[:-bytes_per_pixel]
    if filter_type == 0:
        predictor = np.zeros_like(values)
    elif filter_type == 1:
        predictor = left
    elif filter_type == 2:
        predictor = up
    elif filter_type == 3:
        predictor = (left + up) // 2
    elif filter_type == 4:
        predictor = paeth_predictor(left, up, upper_left)
    else:
        raise ValueError("invalid PNG filter type")
    return np.asarray((values - predictor) % 256, dtype=np.uint8)


def residual_cost(filtered: np.ndarray) -> int:
    values = filtered.astype(np.int16)
    signed_magnitudes = np.minimum(values, 256 - values)
    return int(signed_magnitudes.sum())


def parse_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("invalid PNG signature")
    chunks = []
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        if len(data) - offset < 12:
            raise ValueError("truncated PNG chunk")
        length = struct.unpack_from(">I", data, offset)[0]
        if length > len(data) - offset - 12:
            raise ValueError("truncated PNG data")
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        expected_crc = struct.unpack(">I", data[offset + 8 + length : offset + 12 + length])[0]
        actual_crc = binascii.crc32(chunk_type)
        actual_crc = binascii.crc32(chunk_data, actual_crc) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError("PNG CRC mismatch")
        chunks.append((chunk_type, chunk_data))
        offset += 12 + length
        if chunk_type == b"IEND":
            break
    if offset != len(data):
        raise ValueError("trailing PNG bytes")
    return chunks


def split_compressed_stream(compressed: bytes, boundary_bits: list[int]) -> list[bytes]:
    if len(boundary_bits) != 256:
        raise ValueError("exactly 256 IDAT boundary bits are required")
    # Reserve at least one byte for the last chunk, which carries no bit.
    minimum = [1 if bit else 2 for bit in boundary_bits]
    if len(compressed) < sum(minimum) + 1:
        raise ValueError("compressed stream is too short")
    chunks: list[bytes] = []
    offset = 0
    remaining = len(compressed)
    for index, bit in enumerate(boundary_bits):
        later_minimum = sum(minimum[index + 1 :]) + 1
        maximum = remaining - later_minimum
        target = remaining // (len(boundary_bits) - index + 1)
        candidate = min(target, maximum)
        candidate -= (candidate - bit) % 2
        candidate = max(candidate, minimum[index])
        if candidate > maximum or candidate % 2 != bit:
            raise RuntimeError("cannot realize IDAT parity schedule")
        chunks.append(compressed[offset : offset + candidate])
        offset += candidate
        remaining -= candidate
    chunks.append(compressed[offset:])
    if not chunks[-1] or len(chunks) != 257:
        raise RuntimeError("invalid final IDAT partition")
    if [len(chunk) & 1 for chunk in chunks[:256]] != boundary_bits:
        raise RuntimeError("IDAT parity realization mismatch")
    return chunks


def write_signed_png(array: np.ndarray, certificate: bytes) -> bytes:
    if array.shape != (512, 512, 3) or array.dtype != np.uint8:
        raise ValueError("expected uint8 RGB 512 x 512")
    if len(certificate) != 96:
        raise ValueError("certificate must be 96 bytes")
    bits = np.unpackbits(np.frombuffer(certificate, dtype=np.uint8)).tolist()
    # Filters of the same parity carry the same bit. Prefer the smaller residual.
    scanline_bits = bits[:512]
    boundary_bits = bits[512:]
    scanlines = bytearray()
    previous = np.zeros(array.shape[1] * 3, dtype=np.uint8)
    for row_index, bit in enumerate(scanline_bits):
        row = np.ascontiguousarray(array[row_index].reshape(-1))
        eligible = (0, 2, 4) if bit == 0 else (1, 3)
        candidates = []
        for filter_type in eligible:
            filtered = filtered_row(row, previous, filter_type)
            candidates.append((residual_cost(filtered), filter_type, filtered))
        _, selected_type, selected = min(candidates, key=lambda item: (item[0], item[1]))
        scanlines.append(selected_type)
        scanlines.extend(selected.tobytes())
        previous = row
    compressed = zlib.compress(bytes(scanlines), level=9)
    idat_chunks = split_compressed_stream(compressed, boundary_bits)
    header = struct.pack(">IIBBBBB", array.shape[1], array.shape[0], 8, 2, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + png_chunk(b"IHDR", header)
        + b"".join(png_chunk(b"IDAT", chunk) for chunk in idat_chunks)
        + png_chunk(b"IEND", b"")
    )


def recover_certificate(data: bytes) -> bytes:
    chunks = parse_chunks(data)
    types = [chunk_type for chunk_type, _ in chunks]
    if (
        len(types) != 259
        or types[0] != b"IHDR"
        or types[-1] != b"IEND"
        or any(chunk_type != b"IDAT" for chunk_type in types[1:-1])
    ):
        raise ValueError("unexpected PNG chunk structure")
    header = chunks[0][1]
    if len(header) != 13:
        raise ValueError("invalid IHDR length")
    width, height, depth, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", header
    )
    if (width, height, depth, color) != (512, 512, 8, 2) or compression or filtering or interlace:
        raise ValueError("unexpected PNG header")
    idat = [chunk for chunk_type, chunk in chunks if chunk_type == b"IDAT"]
    stride = width * 3 + 1
    decoder = zlib.decompressobj()
    decompressed = decoder.decompress(b"".join(idat), stride * height + 1)
    if not decoder.eof or len(decompressed) != stride * height:
        raise ValueError("scanline length mismatch")
    bits = [decompressed[row_index * stride] & 1 for row_index in range(height)]
    bits.extend(len(chunk) & 1 for chunk in idat[:256])
    return np.packbits(bits).tobytes()


def pil_decode(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as stream:
        return np.asarray(stream.convert("RGB"), dtype=np.uint8)
