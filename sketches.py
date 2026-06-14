# -*- coding: utf-8 -*-
"""
sketches.py
-----------
스트리밍 알고리즘 핵심 구현 (직접 구현, 외부 스트리밍 라이브러리 미사용)

1) BloomFilter      : 원소 포함 여부 근사 판정 (false positive 가능, false negative 없음)
2) CountMinSketch   : 항목별 빈도 근사 추정 (항상 과대추정 또는 정확, 과소추정 없음)
3) HyperLogLog      : 고유 원소 개수(cardinality) 근사 추정

해시 함수: 두 개의 독립적인 64bit 해시(MD5, SHA1)를 구해 Kirsch-Mitzenmacher의
double hashing(h_i = h1 + i*h2) 기법으로 임의 개수의 해시값을 효율적으로 생성한다.
"""

import hashlib
import numpy as np
from bitarray import bitarray


def double_hash(item: str):
    """문자열 item에 대한 두 개의 독립적인 64bit 정수 해시값(h1, h2) 반환"""
    b = item.encode("utf-8")
    h1 = int.from_bytes(hashlib.md5(b).digest()[:8], "little")
    h2 = int.from_bytes(hashlib.sha1(b).digest()[:8], "little")
    if h2 % 2 == 0:  # h2가 홀수가 되도록 보정 (모듈러 연산 시 주기성 문제 방지)
        h2 += 1
    return h1, h2


# ---------------------------------------------------------------------------
# 1. Bloom Filter
# ---------------------------------------------------------------------------
class BloomFilter:
    """비트 배열 + k개의 해시 함수를 이용한 Bloom Filter"""

    def __init__(self, size_bits: int, num_hashes: int):
        self.size_bits = size_bits
        self.num_hashes = num_hashes
        self.bits = bitarray(size_bits)
        self.bits.setall(0)

    def _indexes(self, h1, h2):
        for i in range(self.num_hashes):
            yield (h1 + i * h2) % self.size_bits

    def add_hash(self, h1, h2):
        for idx in self._indexes(h1, h2):
            self.bits[idx] = 1

    def contains_hash(self, h1, h2) -> bool:
        return all(self.bits[idx] for idx in self._indexes(h1, h2))

    @property
    def memory_bytes(self):
        return self.size_bits / 8

    @staticmethod
    def theoretical_fpr(n_items: int, size_bits: int, num_hashes: int) -> float:
        """이론적 False Positive Rate = (1 - e^{-kn/m})^k"""
        return (1 - np.exp(-num_hashes * n_items / size_bits)) ** num_hashes

    @staticmethod
    def optimal_num_hashes(size_bits: int, n_items: int) -> int:
        return max(1, round((size_bits / n_items) * np.log(2)))


# ---------------------------------------------------------------------------
# 2. Count-Min Sketch
# ---------------------------------------------------------------------------
class CountMinSketch:
    """width x depth 2차원 카운터 배열 + depth개의 해시 함수를 이용한 Count-Min Sketch"""

    def __init__(self, width: int, depth: int):
        self.width = width
        self.depth = depth
        self.table = np.zeros((depth, width), dtype=np.uint32)

    def _indexes(self, h1, h2):
        for d in range(self.depth):
            yield d, (h1 + d * h2) % self.width

    def add_hash(self, h1, h2):
        for d, idx in self._indexes(h1, h2):
            self.table[d, idx] += 1

    def estimate_hash(self, h1, h2) -> int:
        return int(min(self.table[d, idx] for d, idx in self._indexes(h1, h2)))

    @property
    def memory_bytes(self):
        return self.table.nbytes


# ---------------------------------------------------------------------------
# 3. HyperLogLog
# ---------------------------------------------------------------------------
class HyperLogLog:
    """2^p 개의 레지스터를 이용한 HyperLogLog (64bit 해시 기반)"""

    HASH_BITS = 64

    def __init__(self, p: int = 14):
        if not (4 <= p <= 16):
            raise ValueError("p는 4~16 범위를 권장합니다 (m=2^p 레지스터 개수)")
        self.p = p
        self.m = 1 << p
        self.registers = np.zeros(self.m, dtype=np.uint8)
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add_hash(self, h64: int):
        idx = h64 & (self.m - 1)
        w = h64 >> self.p
        rank = self._rho(w)
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def _rho(self, w: int) -> int:
        bits = self.HASH_BITS - self.p
        if w == 0:
            return bits + 1
        return bits - w.bit_length() + 1

    def estimate(self) -> float:
        m = self.m
        Z = 1.0 / np.sum(2.0 ** (-self.registers.astype(np.float64)))
        E = self.alpha * m * m * Z
        if E <= 2.5 * m:
            V = int(np.sum(self.registers == 0))
            if V > 0:
                E = m * np.log(m / V)
        elif E > (1.0 / 30.0) * (1 << 32):
            E = -(1 << 32) * np.log(1 - E / (1 << 32))
        return E

    @property
    def memory_bytes(self):
        return self.registers.nbytes
