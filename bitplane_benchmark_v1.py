#!/usr/bin/env python3
"""
Entropy-Aware Bit-Plane Decomposition & Lossless Weight Compression Benchmark
=============================================================================
Reference implementation and reproducible evaluation script for:
"Entropy-Aware Bit-Plane Decomposition for High-Speed Lossless Compression
of Neural Network Weights"

Authors: Serana Grup SRL Research Team
Address: MD-2012, mun. Chisinau, Str. 31 August 1989, nr. 64, of. 40, Republic of Moldova
Contact: seranagrup@gmail.com
License: Apache License 2.0 (see https://www.apache.org/licenses/LICENSE-2.0)
"""

import gzip
import hashlib
import time
import zlib
from typing import Dict, Tuple

import numpy as np


def generate_synthetic_bf16_weights(
    num_params: int = 16_777_216, std: float = 0.02, seed: int = 42
) -> np.ndarray:
    """
    Generates realistic BF16-represented neural network weights stored as uint16 bit patterns.
    Default size: 16,777,216 parameters (32.00 MiB).
    """
    rng = np.random.default_rng(seed)
    fp32_weights = rng.normal(loc=0.0, scale=std, size=num_params).astype(np.float32)
    # Truncate lower 16 bits of IEEE 754 float32 to obtain BF16 uint16 representation
    bf16_u16 = (fp32_weights.view(np.uint32) >> 16).astype(np.uint16)
    return bf16_u16


def pack_7bit_mantissa(mantissa_u8: np.ndarray) -> bytes:
    """
    Vectorized bit-packing of 7-bit mantissa symbols into contiguous bytes (7 bits/value).
    Packs groups of 8 symbols (56 bits) into 7 bytes with zero padding waste.
    """
    n = mantissa_u8.size
    pad = (8 - (n % 8)) % 8
    if pad:
        padded = np.pad(mantissa_u8, (0, pad), mode="constant")
    else:
        padded = mantissa_u8

    blocks = padded.reshape(-1, 8).astype(np.uint64)
    packed_u64 = np.zeros(blocks.shape[0], dtype=np.uint64)
    for bit_idx in range(8):
        packed_u64 |= (blocks[:, bit_idx] & 0x7F) << (bit_idx * 7)

    # Extract 7 bytes per 8-element block (little-endian)
    packed_bytes = packed_u64.view(np.uint8).reshape(-1, 8)[:, :7]
    return packed_bytes.tobytes()


def unpack_7bit_mantissa(packed_bytes: bytes, num_params: int) -> np.ndarray:
    """
    Vectorized unpacking of 7-bit mantissa bit-stream back to uint8 array.
    """
    num_blocks = (num_params + 7) // 8
    raw_7 = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(num_blocks, 7)
    padded_8 = np.zeros((num_blocks, 8), dtype=np.uint8)
    padded_8[:, :7] = raw_7

    packed_u64 = padded_8.view(np.uint64).reshape(-1)
    blocks = np.empty((num_blocks, 8), dtype=np.uint8)
    for bit_idx in range(8):
        blocks[:, bit_idx] = ((packed_u64 >> (bit_idx * 7)) & 0x7F).astype(np.uint8)

    return blocks.reshape(-1)[:num_params]


def compress_bitplane_bf16(bf16_u16: np.ndarray, level: int = 3) -> Tuple[bytes, bytes, bytes]:
    """
    Decomposes BF16 uint16 tensor into Sign (1-bit), Exponent (8-bit delta), and Mantissa (7-bit)
    planes, applying independent entropy coding to each stream.
    """
    # 1. Bit-field segregation
    sign = ((bf16_u16 >> 15) & 0x1).astype(np.uint8)
    exp = ((bf16_u16 >> 7) & 0xFF).astype(np.uint8)
    mant = (bf16_u16 & 0x7F).astype(np.uint8)

    # 2. Sign plane: 1-bit packing + entropy coding
    sign_packed = np.packbits(sign).tobytes()
    c_sign = zlib.compress(sign_packed, level=level)

    # 3. Exponent plane: modular byte-level delta preconditioning + entropy coding
    exp_delta = np.empty_like(exp)
    exp_delta[0] = exp[0]
    exp_delta[1:] = np.subtract(exp[1:], exp[:-1], dtype=np.uint8)
    c_exp = zlib.compress(exp_delta.tobytes(), level=level)

    # 4. Mantissa plane: 7-bit packing (raw/adaptive pass-through if incompressible)
    mant_packed = pack_7bit_mantissa(mant)
    c_mant_z = zlib.compress(mant_packed, level=1)
    # Adaptive entropy bypass: skip compression overhead if stream is incompressible noise
    c_mant = c_mant_z if len(c_mant_z) < len(mant_packed) else mant_packed

    return c_sign, c_exp, c_mant


def decompress_bitplane_bf16(
    c_sign: bytes, c_exp: bytes, c_mant: bytes, num_params: int
) -> np.ndarray:
    """
    Reconstructs bit-exact BF16 uint16 tensor from compressed bit-plane streams.
    """
    # 1. Restore Sign plane
    sign_packed = np.frombuffer(zlib.decompress(c_sign), dtype=np.uint8)
    sign = np.unpackbits(sign_packed)[:num_params].astype(np.uint16)

    # 2. Restore Exponent plane via prefix cumulative sum (mod 256)
    exp_delta = np.frombuffer(zlib.decompress(c_exp), dtype=np.uint8)
    exp = np.cumsum(exp_delta, dtype=np.uint64).astype(np.uint8).astype(np.uint16)

    # 3. Restore Mantissa plane
    expected_packed_len = ((num_params + 7) // 8) * 7
    if len(c_mant) == expected_packed_len:
        mant_packed = c_mant
    else:
        mant_packed = zlib.decompress(c_mant)
    mant = unpack_7bit_mantissa(mant_packed, num_params).astype(np.uint16)

    # 4. Reassemble IEEE 754 BF16 layout
    restored = (sign << 15) | (exp << 7) | mant
    return restored


def run_benchmark() -> Dict[str, dict]:
    """
    Executes full compression ratio, throughput, and SHA-256 bit-exactness verification.
    """
    weights = generate_synthetic_bf16_weights(num_params=16_777_216)
    raw_bytes = weights.tobytes()
    raw_mb = len(raw_bytes) / (1024 * 1024)
    orig_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    results = {}

    # Baseline 1: Gzip (level 6)
    t0 = time.perf_counter()
    gz_blob = gzip.compress(raw_bytes, compresslevel=6)
    t_comp = time.perf_counter() - t0
    t0 = time.perf_counter()
    gz_restored = gzip.decompress(gz_blob)
    t_decomp = time.perf_counter() - t0
    assert hashlib.sha256(gz_restored).hexdigest() == orig_sha256
    results["Gzip (level 6)"] = {
        "size_mb": len(gz_blob) / (1024 * 1024),
        "ratio": len(raw_bytes) / len(gz_blob),
        "comp_mb_s": raw_mb / t_comp,
        "decomp_mb_s": raw_mb / t_decomp,
    }

    # Baseline 2: Raw Zlib / Deflate (level 6)
    t0 = time.perf_counter()
    zl_blob = zlib.compress(raw_bytes, level=6)
    t_comp = time.perf_counter() - t0
    t0 = time.perf_counter()
    zl_restored = zlib.decompress(zl_blob)
    t_decomp = time.perf_counter() - t0
    assert hashlib.sha256(zl_restored).hexdigest() == orig_sha256
    results["Raw Zlib (level 6)"] = {
        "size_mb": len(zl_blob) / (1024 * 1024),
        "ratio": len(raw_bytes) / len(zl_blob),
        "comp_mb_s": raw_mb / t_comp,
        "decomp_mb_s": raw_mb / t_decomp,
    }

    # Proposed: Entropy-Aware Bit-Plane Decomposition + Delta
    t0 = time.perf_counter()
    c_sign, c_exp, c_mant = compress_bitplane_bf16(weights, level=3)
    t_comp = time.perf_counter() - t0

    t0 = time.perf_counter()
    restored = decompress_bitplane_bf16(c_sign, c_exp, c_mant, weights.size)
    t_decomp = time.perf_counter() - t0

    restored_sha256 = hashlib.sha256(restored.tobytes()).hexdigest()
    assert restored_sha256 == orig_sha256, "Bit-exactness verification failed!"

    total_compressed = len(c_sign) + len(c_exp) + len(c_mant)
    results["Bit-Plane + Delta (Ours)"] = {
        "size_mb": total_compressed / (1024 * 1024),
        "ratio": len(raw_bytes) / total_compressed,
        "comp_mb_s": raw_mb / t_comp,
        "decomp_mb_s": raw_mb / t_decomp,
        "stream_breakdown_mb": {
            "sign": round(len(c_sign) / (1024 * 1024), 3),
            "exponent": round(len(c_exp) / (1024 * 1024), 3),
            "mantissa": round(len(c_mant) / (1024 * 1024), 3),
        },
        "sha256_verified": True,
    }

    print(f"Original Tensor Size : {raw_mb:.2f} MiB (BF16, {weights.size:,} params)")
    print(f"Original SHA-256     : {orig_sha256[:16]}...")
    print("-" * 72)
    print(f"{'Method':<28} | {'Size (MiB)':<10} | {'Ratio':<7} | {'Comp MB/s':<10} | {'Decomp MB/s':<11}")
    print("-" * 72)
    for name, m in results.items():
        print(
            f"{name:<28} | {m['size_mb']:<10.2f} | {m['ratio']:<6.2f}x | "
            f"{m['comp_mb_s']:<10.1f} | {m['decomp_mb_s']:<11.1f}"
        )
    print("-" * 72)
    bd = results["Bit-Plane + Delta (Ours)"]["stream_breakdown_mb"]
    print(f"Bit-Plane Stream Sizes: Sign={bd['sign']} MiB, Exponent={bd['exponent']} MiB, Mantissa={bd['mantissa']} MiB")
    print(f"Bit-Exact SHA-256 Match: {results['Bit-Plane + Delta (Ours)']['sha256_verified']}")

    return results


if __name__ == "__main__":
    run_benchmark()
