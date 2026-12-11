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

"""Unit & numerical verification tests for SelectSwap QROM & Task 3 Givens rotations."""

from __future__ import annotations

import numpy as np
import pytest
import select_swap_qrom as ssq


def test_select_swap_lam1_matches_unary_qrom():
    ct, ut, qe = ssq.select_swap_cost(512, 42, 1, "measurement")
    assert ct == 510
    assert ut == 23
    assert qe == 0


def test_select_swap_invalid_lam_raises():
    with pytest.raises(ValueError):
        ssq.select_swap_cost(128, 16, 3)


def test_givens_decomposition_exact_and_quantization_scales():
    rng = np.random.default_rng(42)
    q, r = np.linalg.qr(rng.standard_normal((16, 16)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rots = ssq.decompose_givens_so(q)
    assert len(rots) == 16 * 15 // 2
    u_exact = ssq.reconstruct_givens_so(16, rots, angle_bits=None)
    assert np.linalg.norm(q - u_exact, ord=2) < 1e-12

    err_12 = ssq.verify_givens_precision(16, 12, seed=42)
    err_16 = ssq.verify_givens_precision(16, 16, seed=42)
    assert err_16 < err_12 / 10.0

    # Sign-flipped SO(16) block with entry_tol=5e-3 must flip negative pivots (not trap err=2.0).
    u_neg = np.diag([-1.0, -1.0] + [1.0] * 14)
    u_neg[2:, 2:] = np.eye(14) + 1e-4 * (q[2:, 2:] - q[2:, 2:].T)
    q_neg, _ = np.linalg.qr(u_neg)
    if np.linalg.det(q_neg) < 0:
        q_neg[:, 2] *= -1.0
    rots_tol = ssq.decompose_givens_so(q_neg, entry_tol=5e-3)
    assert np.linalg.norm(q_neg - ssq.reconstruct_givens_so(16, rots_tol), ord=2) < 0.05


def test_femoco_streamed_select_swap_yields_large_tq_gain():
    res = ssq.femoco_df_givens_benchmark(
        n_spatial_orbitals=54,
        n_fragments=360,
        rank_per_frag=18,
        angle_bits=16,
        uncompute_mode="measurement",
        label_prefix="T3-FeMoCo54-streamed",
    )
    assert res.lam > 1
    assert res.speedup_vs_lam1 > 3.0


@pytest.mark.parametrize("n_orb,n_frag,rank,beta", [(54, 360, 18, 16), (76, 394, 36, 18)])
def test_femoco_chunked_dominates_both_streamed_and_packed(n_orb, n_frag, rank, beta):
    streamed = ssq.femoco_df_givens_benchmark(
        n_orb, n_frag, rank, beta, label_prefix="streamed"
    )
    packed = ssq.femoco_df_givens_benchmark(
        n_orb, n_frag, rank, beta, label_prefix="packed"
    )
    chunked = ssq.optimize_femoco_chunked_qrom(
        n_orb, n_frag, rank, beta, allow_dirty_borrow=False, label="chunked"
    )
    assert chunked.tq_product <= streamed.tq_product
    assert chunked.tq_product <= packed.tq_product
    assert chunked.chunk_k >= 1
    assert chunked.chunk_k <= n_orb - 1


def test_femoco_dirty_borrow_never_exceeds_idle_spin_orbitals():
    res = ssq.optimize_femoco_chunked_qrom(
        54, 360, 18, 16, allow_dirty_borrow=True, label="dirty"
    )
    assert 0 <= res.dirty_borrowed <= 2 * 54
    clean = ssq.optimize_femoco_chunked_qrom(
        54, 360, 18, 16, allow_dirty_borrow=False, label="clean"
    )
    # Clean lam=1 is always inside the dirty search space, so dirty never regresses vs clean lam=1.
    assert res.tq_product <= clean.baseline_lam1_tq


def test_hwp_beats_naive_when_n_equal_angles_ge_4():
    beta = 16
    # For n=2 (spin up+down), HWP needs hw_bits=2 adds + 2 Toffolis, slightly MORE than 2*(beta-2)!
    # For n=4 (e.g. 2 spin x 2 time/Trotter replicas), HWP cuts 4->3 adds, beating naive cleanly!
    naive_2 = 2 * (beta - 2)
    assert ssq.hwp_rotation_toffolis(2, beta) >= naive_2
    naive_4 = 4 * (beta - 2)
    assert ssq.hwp_rotation_toffolis(4, beta) < naive_4
    naive_8 = 8 * (beta - 2)
    assert ssq.hwp_rotation_toffolis(8, beta) < naive_8 * 0.65


def test_givens_pruning_threshold_monotone():
    e0, f0, _, tot = ssq.verify_givens_pruning(24, 16, threshold=0.0, seed=7)
    e1, f1, _, _ = ssq.verify_givens_pruning(24, 16, threshold=1e-2, seed=7)
    assert f0 == 0.0 and f1 >= 0.0 and tot == 24 * 23 // 2
    assert e1 >= e0 - 1e-12


def test_localized_so_givens_pruning_beats_haar():
    err_loc, frac_loc, kept_loc, tot = ssq.verify_localized_givens_pruning(
        54, xi=2.0, angle_bits=16, threshold=1e-4, seed=2026
    )
    err_haar, frac_haar, _, _ = ssq.verify_localized_givens_pruning(
        54, xi=1e6, angle_bits=16, threshold=1e-4, seed=2026
    )
    assert tot == 54 * 53 // 2
    assert frac_loc > 0.45
    assert frac_haar < 0.05
    assert err_loc < 5e-4

    dense = ssq.optimize_femoco_chunked_qrom(54, 360, 18, 16, allow_dirty_borrow=False)
    m_rot_pruned = max(1, round(53 * (kept_loc / tot)))
    pruned = ssq.optimize_femoco_chunked_qrom(
        54, 360, 18, 16, allow_dirty_borrow=False, m_rot_override=m_rot_pruned
    )
    assert pruned.tq_product < dense.tq_product


def test_rcm_reordering_restores_scrambled_localized_givens():
    before, after = ssq.verify_rcm_scrambled_givens_pruning(
        54, xi=2.0, angle_bits=16, threshold=1e-4, seed=2026
    )
    err_b, frac_b, kept_b, tot = before
    err_a, frac_a, kept_a, _ = after
    assert frac_b < 0.05
    assert frac_a > 0.35
    assert kept_a < kept_b
    assert err_a < 5e-4
    dense = ssq.optimize_femoco_chunked_qrom(54, 360, 18, 16, allow_dirty_borrow=False)
    rcm_opt = ssq.optimize_femoco_chunked_qrom(
        54, 360, 18, 16, allow_dirty_borrow=False, m_rot_override=max(1, round(53 * (kept_a / tot)))
    )
    assert rcm_opt.tq_product < dense.tq_product


def test_spin_orbital_femoco_54_and_76_rcm_hwp_boundary():
    r54_std = ssq.spin_orbital_localized_rcm_pareto(54, 360, 18, 16, xi=2.0, n_equal_angles=2, use_hwp=False)
    r54_hwp2 = ssq.spin_orbital_localized_rcm_pareto(54, 360, 18, 16, xi=2.0, n_equal_angles=2, use_hwp=True)
    r76_std = ssq.spin_orbital_localized_rcm_pareto(76, 394, 36, 18, xi=2.0, n_equal_angles=2, use_hwp=False)
    r76_hwp4 = ssq.spin_orbital_localized_rcm_pareto(76, 394, 36, 18, xi=2.0, n_equal_angles=4, use_hwp=True)
    assert r54_std["n_spin_orbitals"] == 108 and r76_std["n_spin_orbitals"] == 152
    assert r54_std["vs_dense"] > 1.80 and r76_std["vs_dense"] > 2.40
    # HWP at n_eq=2 is strictly slower than standard phase-gradient (1.07x > 1.0x), while n_eq=4 wins.
    assert r54_hwp2["rot_mult"] > 1.0 and r54_std["rcm_tq"] < r54_hwp2["rcm_tq"]
    assert r76_hwp4["rot_mult"] < 0.90 and r76_hwp4["rcm_tq"] < r76_std["rcm_tq"]
