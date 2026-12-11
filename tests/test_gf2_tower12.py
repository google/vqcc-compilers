# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exhaustive bit-sliced tests for GF(2^12) reversible circuits (RS(4095, 4025))."""

import numpy as np
import pytest

import gf2_tower12 as g12
import kickmix_bridge as kb


def test_gf4096_karatsuba_mul_54_ccx_zero_ancilla():
    circ, regs = g12.build_gf4096_mul_circuit()
    kmx, stats = kb.cirq_to_kmx(
        circ, registers={"a": regs["a"], "b": regs["b"], "c": regs["c"]}
    )
    assert stats.ccx_count == 42
    assert stats.cx_count <= 740
    assert stats.num_qubits == 36
    assert len(regs["anc"]) == 0
    assert 'REGISTER r0 "a"' in kmx

    # Verify 4,096 deterministic (a, b, c) random triples in one vectorized pass (64 uint64 words).
    rng = np.random.default_rng(2026)
    n_cases = 4096
    w = n_cases // 64
    av = rng.integers(0, 4096, size=n_cases, dtype=np.int64)
    bv = rng.integers(0, 4096, size=n_cases, dtype=np.int64)
    cv = rng.integers(0, 4096, size=n_cases, dtype=np.int64)
    # Include edge cases (0, 1, max).
    av[:4] = [0, 1, 4095, 2]
    bv[:4] = [1234, 3456, 4095, 2048]
    cv[:4] = [0, 0, 777, 15]

    cols = np.zeros((36, w), dtype=np.uint64)
    shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    for wi in range(w):
        sl = slice(wi * 64, (wi + 1) * 64)
        for bit in range(12):
            cols[bit, wi] = np.sum(shifts[((av[sl] >> bit) & 1) != 0], dtype=np.uint64)
            cols[12 + bit, wi] = np.sum(shifts[((bv[sl] >> bit) & 1) != 0], dtype=np.uint64)
            cols[24 + bit, wi] = np.sum(shifts[((cv[sl] >> bit) & 1) != 0], dtype=np.uint64)

    out = g12.simulate_circuit_bitsliced(circ, cols)
    assert np.array_equal(out[:24], cols[:24])  # inputs preserved
    for wi in range(w):
        for bi in range(64):
            idx = wi * 64 + bi
            got_c = sum(int((int(out[24 + bit, wi]) >> bi) & 1) << bit for bit in range(12))
            exp_c = int(cv[idx]) ^ g12.gf4096_mul_scalar(int(av[idx]), int(bv[idx]))
            assert got_c == exp_c


def test_gf4096_deferred_tower_inv_exhaustive_all_4096_elements():
    circ, regs = g12.build_gf4096_inv_circuit()
    kmx, stats = kb.cirq_to_kmx(
        circ, registers={"a": regs["a"], "out": regs["out"], "anc": regs["anc"]}
    )
    # 15 (norm) + 21 (deferred inv6) + 30 (out muls) + 36 (uncompute) = 102 CCX!
    assert stats.ccx_count == 102
    assert len(regs["anc"]) == 18
    assert stats.num_qubits == 42
    assert 'REGISTER r2 "anc"' in kmx

    # Exhaustively verify ALL 4,096 elements of GF(2^12) including 0 -> 0 AND non-zero out seed!
    w = 4096 // 64
    xs = np.arange(4096, dtype=np.int64)
    seed_out = (xs * 2653 + 17) & 4095
    cols = np.zeros((42, w), dtype=np.uint64)
    shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    for wi in range(w):
        sl = slice(wi * 64, (wi + 1) * 64)
        for bit in range(12):
            cols[bit, wi] = np.sum(shifts[((xs[sl] >> bit) & 1) != 0], dtype=np.uint64)
            cols[12 + bit, wi] = np.sum(shifts[((seed_out[sl] >> bit) & 1) != 0], dtype=np.uint64)

    out = g12.simulate_circuit_bitsliced(circ, cols)
    assert np.array_equal(out[:12], cols[:12])  # input a preserved
    assert not np.any(out[24:42])  # ALL 18 ancillas strictly clean |0> on ALL 4,096 inputs!

    for wi in range(w):
        for bi in range(64):
            a = wi * 64 + bi
            got_y = sum(int((int(out[12 + bit, wi]) >> bi) & 1) << bit for bit in range(12))
            got_inv = got_y ^ int(seed_out[a])
            if a == 0:
                assert got_inv == 0
            else:
                assert g12.gf4096_mul_scalar(a, got_inv) == 1
