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

"""Deterministic unit tests for register_allocator.py (interval pool + Bennett DP + RS4095)."""

from __future__ import annotations

import pytest

import register_allocator as ra


def test_interval_allocator_zero_aliasing_and_exact_reuse() -> None:
    spans = [
        ra.RegisterSpan("io_x", 18, 0, 5, pinned=True),
        ra.RegisterSpan("io_out", 17, 0, 5, pinned=True),
        ra.RegisterSpan("qrom_anc", 8, 0, 1),
        ra.RegisterSpan("acc", 20, 0, 4),
        ra.RegisterSpan("carry_anc", 8, 1, 2),
        ra.RegisterSpan("uncomp_anc", 8, 3, 4),
    ]
    res = ra.allocate_registers(spans, strategy="best")
    ra.verify_allocation(res)
    # qrom_anc, carry_anc, and uncomp_anc are pairwise disjoint -> share 8 qubits!
    assert res.liveness_lower_bound == 18 + 17 + 20 + 8
    assert res.peak_qubits == res.liveness_lower_bound
    assert res.saved_qubits == 16
    assert res.cost_ratio_vs_naive(q_exp=2) > 1.5


def test_interval_allocator_detects_aliasing_and_bad_inputs() -> None:
    with pytest.raises(ValueError):
        ra.RegisterSpan("bad", 0, 0, 1)
    with pytest.raises(ValueError):
        ra.RegisterSpan("bad", 4, 2, 2)
    with pytest.raises(ValueError):
        ra.allocate_registers([
            ra.RegisterSpan("dup", 4, 0, 1),
            ra.RegisterSpan("dup", 4, 1, 2),
        ])

    # Manually construct colliding result and ensure verifier catches it.
    s1 = ra.RegisterSpan("a", 4, 0, 2)
    s2 = ra.RegisterSpan("b", 4, 1, 3)
    bad = ra.AllocationResult(
        offsets={"a": 0, "b": 2},
        spans={"a": s1, "b": s2},
        peak_qubits=6,
        naive_total_qubits=8,
        liveness_lower_bound=8,
    )
    with pytest.raises(AssertionError):
        ra.verify_allocation(bad)


def test_bennett_pebble_dp_exact_small_values() -> None:
    # W[k][L] exact known small values:
    # L=1, k>=1 -> 1; L=2, k=2 -> W[2][1]+W[1][1]+W[1][1] = 3.
    # L=3, k=2 -> m=1: W[2][1]+W[1][2]+W[1][1] = inf; m=2: W[2][2]+W[1][1]+W[1][2]=inf (impossible with 2 pebbles!)
    # L=3, k=3 -> m=1: 1+3+1=5; m=2: 3+1+1=5? Wait: W[2][2]=3, W[2][1]=1 -> min(1+3+1, 3+1+3)=5!
    W = ra.min_pebble_evals_table(4, 4)
    assert W[1][1] == 1
    assert W[2][2] == 3
    assert W[2][3] >= 10**18  # Knill/Bennett lower bound: 2 pebbles reach at most L = 2^(2-1) = 2!
    assert W[3][3] == 5
    assert W[3][4] == 9       # m=2: W[3][2] + W[2][2] + W[2][2] = 3 + 3 + 3 = 9!
    assert W[4][4] == 7       # save-all: 1+1+1+1 fwd + 3 inv = 7!


def test_pebble_dp_q2_prefers_fewer_pebbles_than_q1() -> None:
    p1 = ra.optimal_pebble_dp(70, base_q=1000, step_q=800, step_t=5000, q_exp=1)
    p2 = ra.optimal_pebble_dp(70, base_q=1000, step_q=800, step_t=5000, q_exp=2)
    assert p2.max_pebbles <= p1.max_pebbles
    assert p2.peak_qubits < 1000 + 70 * 800  # strictly better than naive save-all
    # Compare against naive save-all (k=70):
    naive_q = 1000 + 70 * 800
    naive_t = 2 * 70 * 5000
    assert p2.objective_cost < (naive_q ** 2) * naive_t


def test_rs4095_q2t_pebbled_bm_dominates_baselines() -> None:
    ranked = ra.compare_rs4095_q2t()
    assert len(ranked) == 7
    assert ranked == sorted(ranked, key=lambda r: r.q2t_cost)
    best = ranked[0]
    by_name = {r.label: r for r in ranked}
    # Pebbled syndrome-only BM beats naive save-all by >10x and full-codeword by >50x in Q^2*T!
    assert best.label == "synd_bm_pebble_compact"
    assert by_name["synd_bm_nopebble_compact"].q2t_cost / best.q2t_cost > 10.0
    assert by_name["full_cw_bm_nopebble_naive"].q2t_cost / best.q2t_cost > 50.0
    assert best.peak_qubits < by_name["synd_bm_nopebble_compact"].peak_qubits / 4.0
    assert best.forney_ccx < by_name["synd_bm_pebble_naive"].forney_ccx
