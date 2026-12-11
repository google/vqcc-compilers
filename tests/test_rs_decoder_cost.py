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

"""Unit & fuzz verification tests for Task 2 GF(2^m) Reed-Solomon key-equation decoders."""

from __future__ import annotations

import pytest
import gf2_circuits as gf2c
import rs_decoder_cost as rs


@pytest.mark.parametrize("m", [4, 6, 8])
def test_gf2m_field_axioms(m: int):
    gf = rs.GF2m(m)
    for a in [1, 2, 3, gf.size - 1, gf.size // 2]:
        inv = gf.inv(a)
        assert gf.mul(a, inv) == 1
        assert gf.add(a, a) == 0


@pytest.mark.parametrize("m,t", [(4, 2), (6, 4), (8, 6)])
@pytest.mark.parametrize("solver", ["eea", "bm", "bm_cached", "ibm"])
def test_rs_decoder_exact_recovery(m: int, t: int, solver: str):
    st = rs.benchmark_solver(solver, m, t, trials=40, seed=123 + m + t)
    assert st.pass_rate == 1.0
    if solver == "ibm":
        assert st.worst_invs == 0
    if solver == "bm_cached":
        assert st.worst_invs <= t


@pytest.mark.parametrize("m,expected_mul,expected_inv", [(4, 9, 9), (6, 18, 24), (8, 27, 45)])
def test_karatsuba_and_tower_exact_exhaustive(m: int, expected_mul: int, expected_inv: int):
    poly = rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, poly)
    tower = gf2c.CompositeFieldTower(m, poly)

    assert gf2c.karatsuba_mul_toffolis(m) == expected_mul
    assert tower.mul_toffolis() == expected_mul
    assert tower.inv_toffolis() == expected_inv

    # Exhaustive inversion verification on every nonzero element.
    for a in range(1, gf.size):
        assert tower.from_tower(tower.to_tower(a)) == a
        ctr = gf2c.AndCounter()
        inv_a = tower.inv(a, ctr)
        assert inv_a == gf.inv(a)
        assert ctr.ands == expected_inv

    # Exhaustive multiplication verification (full table for m<=6, full 256x256 for m=8).
    for a in range(gf.size):
        for b in range(gf.size):
            ref = gf.mul(a, b)
            assert gf2c.gf_mul_karatsuba(a, b, m, poly) == ref
            if m <= 6 or (a % 17 == 0 and b % 13 == 0):
                assert tower.mul(a, b) == ref


def test_bm_cached_halves_inversions_and_tower_beats_schoolbook():
    bm_sb = rs.benchmark_solver("bm", 8, 8, trials=50, seed=7, backend="schoolbook")
    bmc_sb = rs.benchmark_solver("bm_cached", 8, 8, trials=50, seed=7, backend="schoolbook")
    bmc_tw = rs.benchmark_solver("bm_cached", 8, 8, trials=50, seed=7, backend="karatsuba_tower")
    assert bmc_sb.worst_invs <= 8
    assert bmc_sb.worst_invs < bm_sb.worst_invs
    assert bmc_tw.tq_product * 2.4 < bmc_sb.tq_product


def test_coherent_static_schedule_accounts_for_cswaps():
    bm_st = rs.benchmark_solver(
        "bm_cached", 8, 8, trials=20, seed=7, backend="karatsuba_tower", schedule="coherent_static"
    )
    ibm_st = rs.benchmark_solver(
        "ibm", 8, 8, trials=20, seed=7, backend="karatsuba_tower", schedule="coherent_static"
    )
    assert bm_st.cswap_toff > 0 and ibm_st.cswap_toff > 0
    assert bm_st.tq_product < ibm_st.tq_product


def test_ibm_uses_zero_inversions_and_beats_eea_at_gf256():
    eea = rs.benchmark_solver("eea", 8, 8, trials=50, seed=7)
    ibm = rs.benchmark_solver("ibm", 8, 8, trials=50, seed=7)
    assert eea.pass_rate == 1.0 and ibm.pass_rate == 1.0
    assert ibm.worst_invs == 0
    assert ibm.tq_product < eea.tq_product
