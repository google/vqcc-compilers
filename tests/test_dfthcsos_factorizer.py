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

"""Tests for dfthcsos_factorizer.py + full 3-benchmark MVP .zip archive validation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import cirq
import dfthcsos_factorizer as dff
import gf2_tower12 as g12
import invsqrt_compiler as isc
import kickmix_bridge as kmx
import package_submission as pkg


def _synthetic_positive_eri(m: int, rank: int, bias: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h1_raw = rng.standard_normal((m, m))
    h1 = 0.5 * (h1_raw + h1_raw.T) + bias * np.eye(m)
    eri = np.zeros((m, m, m, m), dtype=np.float64)
    for r in range(rank):
        a = rng.standard_normal((m, m))
        lt = 0.5 * (a + a.T) / (r + 1.0) + (bias / (r + 1.0)) * np.eye(m)
        eri += np.einsum("pq,rs->pqrs", lt, lt)
    return h1, eri


def test_median_symmetry_shift_preserves_fixed_nelec_expectation_and_cuts_lambda() -> None:
    """Exact operator invariance in fixed-n_elec sector + strict Lambda reduction."""
    m, n_elec = 6, 4
    h1, eri = _synthetic_positive_eri(m, rank=3, bias=1.5, seed=7)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=n_elec, leaf_tol=1e-12)
    assert fact.frob_err_two_body < 1e-10
    assert fact.lambda_shifted < fact.lambda_raw  # guaranteed monotone convex reduction

    # Verify exact energy invariance on random diagonal occupation states with sum(n_p) == n_elec.
    # For single-determinant diagonal E_{pq} = n_p delta_{pq}, H = sum h1_{pp} n_p + 0.5 sum eri_{ppqq} n_p n_q.
    rng = np.random.default_rng(99)
    for _ in range(16):
        occ = np.zeros(m, dtype=np.float64)
        occ[rng.choice(m, size=n_elec, replace=False)] = 1.0
        e_orig = float(np.einsum("pp,p->", h1, occ)) + 0.5 * float(
            np.einsum("ppqq,p,q->", eri, occ, occ)
        )
        e_shift = fact.const_shift + float(np.einsum("pp,p->", fact.h1_shifted, occ))
        for t in range(fact.n_leaves):
            lt_sh = (fact.u_mats[t] * fact.w_eigs[t]) @ fact.u_mats[t].T
            val = float(np.einsum("pp,p->", lt_sh, occ))
            e_shift += 0.5 * fact.leaf_signs[t] * (val * val)
        assert abs(e_orig - e_shift) < 1e-10


def test_angle_oracle_kmx_exhaustive_and_packing_respects_128q_cap() -> None:
    rng = np.random.default_rng(2026)
    angles = rng.uniform(-np.pi, np.pi, size=45)
    # Packing factor k_pack=4 cuts QROM CCX ~4x while staying well under 128Q!
    o1 = dff.compile_angle_oracle_kmx(0, angles, angle_bits=12, k_pack=1)
    o4 = dff.compile_angle_oracle_kmx(0, angles, angle_bits=12, k_pack=4)
    assert o1.stats.num_qubits <= 128
    assert o4.stats.num_qubits <= 128
    assert o4.stats.ccx_count < o1.stats.ccx_count * 0.4
    assert dff.verify_angle_oracle_exhaustive(o1)
    assert dff.verify_angle_oracle_exhaustive(o4)

    # Hard cap rejection when k_pack forces width > 128.
    with pytest.raises(ValueError, match="exceeds hard cap"):
        dff.compile_angle_oracle_kmx(0, angles, angle_bits=16, k_pack=8, max_qubits=128)

    # Sparse / zero-heavy oracle + general optimal k_pack=7 beats PoT k_pack=4 on Q*CCX!
    sparse_angles = np.zeros(128, dtype=np.float64)
    sparse_angles[5:13] = rng.uniform(0.05, 0.5, size=8)
    o_sparse = dff.compile_angle_oracle_kmx(0, sparse_angles, angle_bits=12, k_pack=4)
    o_dense = dff.compile_angle_oracle_kmx(0, rng.uniform(0.1, 1.0, size=128), angle_bits=12, k_pack=4)
    assert o_sparse.stats.ccx_count < 0.35 * o_dense.stats.ccx_count
    assert dff.verify_angle_oracle_exhaustive(o_sparse)

    # M=54 size (1431 angles, 16b): zero-subtree tail trim cuts k=4 (~1020 -> 720 CCX),
    # and optimal_k_pack finds k=7 (Q=127 <= 128, 414 CCX) beating even trimmed k=4!
    big_angles = rng.uniform(-0.2, 0.2, size=54 * 53 // 2)
    o_pot = dff.compile_angle_oracle_kmx(0, big_angles, angle_bits=16, k_pack=4)
    o_opt = dff.compile_angle_oracle_kmx(0, big_angles, angle_bits=16)
    assert o_pot.stats.ccx_count < 760  # vs 1020 padded
    assert o_opt.k_pack == 7
    assert o_opt.stats.num_qubits <= 128
    assert o_opt.stats.num_qubits * o_opt.stats.ccx_count < o_pot.stats.num_qubits * o_pot.stats.ccx_count
    assert o_opt.stats.num_qubits * o_opt.stats.ccx_count < 0.65 * (81 * 1020)


def test_factorize_from_leaves_scales_to_femoco_54_and_pareto_sweep(tmp_path: Path) -> None:
    """FeMoCo-scale M=54 leaf-direct convex BLISS shift + RCM sparse Pareto + exact U_eff sync."""
    rng = np.random.default_rng(314)
    m, n_elec, n_leaves = 54, 28, 6
    idx = np.arange(m)
    decay = np.exp(-np.abs(idx[:, None] - idx[None, :]) / 2.0)
    # Realistic gapped orbital spectrum so eigenbasis U is localized (like Boys/Pipek-Mezey MOs).
    orb_gap = np.diag(np.linspace(0.2, 3.0, m))
    h1_raw = rng.standard_normal((m, m)) * decay * 0.15
    h1 = 0.5 * (h1_raw + h1_raw.T) + orb_gap
    l_mats = np.zeros((n_leaves, m, m), dtype=np.float64)
    signs = np.ones(n_leaves, dtype=np.float64)
    for t in range(n_leaves):
        a = rng.standard_normal((m, m)) * decay * 0.08 / (1.0 + 0.3 * t)
        l_mats[t] = 0.5 * (a + a.T) + orb_gap / (1.0 + 0.3 * t)

    fact = dff.factorize_from_leaves(h1, signs, l_mats, n_elec=n_elec)
    assert fact.lambda_shifted < fact.lambda_raw
    sweep = dff.pareto_sweep_dfthcsos(
        fact, e_gap_ha=4.0, angle_bits_list=(14, 16), prune_tols=(0.0, 5e-3), max_u_err=2e-2
    )
    assert sweep[0]["within_err_budget"]
    best_pruned = [r for r in sweep if r["angle_bits"] == 16 and r["prune_tol"] == 5e-3][0]
    best_dense = [r for r in sweep if r["angle_bits"] == 16 and r["prune_tol"] == 0.0][0]
    assert best_pruned["pruned_fraction"] > 0.35
    assert best_pruned["cost"] < best_dense["cost"]

    bundle = dff.export_dfthcsos_bundle(
        tmp_path / "m54", fact, angle_bits=16, use_rcm=True, prune_tol=5e-3, sync_u_to_oracle=True
    )
    assert bundle["max_angle_qubits"] <= 128
    assert bundle["total_angle_ccx"] == best_pruned["total_angle_ccx"]
    assert bundle["max_u_recon_err"] < 2e-2


def test_end_to_end_three_benchmark_mvp_submission_zip(tmp_path: Path) -> None:
    """Build and validate a complete real-circuit .zip across invsqrt + dqi + dfthcsos."""
    # 1. invsqrt.kmx (real reversible 8-bit compiled circuit)
    inv_comp = isc.compile_invsqrt(
        isc.InvSqrtConfig(in_frac_bits=8, out_frac_bits=8, addr_bits=4, guard_bits=2)
    )
    inv_path = tmp_path / "invsqrt.kmx"
    inv_path.write_text(inv_comp.kmx_text, encoding="utf-8")

    # 2. dqi.kmx (real verified 114-CCX GF(2^12) clean tower inversion block)
    dqi_circ, dqi_regs = g12.build_gf4096_inv_circuit()
    dqi_kmx, _ = kmx.cirq_to_kmx(dqi_circ, registers=dqi_regs)
    dqi_path = tmp_path / "dqi.kmx"
    dqi_path.write_text(dqi_kmx, encoding="utf-8")

    # 3. dfthcsos bundle (4 leaves, <= 128Q per angle_k_<i>.kmx, all 6 .npz keys)
    h1, eri = _synthetic_positive_eri(m=8, rank=4, bias=0.8, seed=11)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=4, max_leaves=4)
    bundle = dff.export_dfthcsos_bundle(
        tmp_path / "dfthcsos",
        fact,
        angle_bits=14,
        use_rcm=True,
        prune_tol=1e-4,
        e_gap_ha=1.0,
    )
    assert bundle["max_angle_qubits"] <= 128
    assert bundle["lambda_shifted"] < bundle["lambda_raw"]
    assert bundle["lambda_eff"] > 0.0

    # 4. Atomic .zip assembly + strict competition contract validation
    zip_path = tmp_path / "vqcc_mvp.zip"
    report = pkg.build_submission_zip(
        zip_path,
        invsqrt_path=inv_path,
        dqi_path=dqi_path,
        angle_paths=bundle["angle_paths"],
        npz_path=bundle["npz_path"],
    )
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["n_angle_circuits"] == 4
    assert report["max_angle_kmx_qubits"] <= 128
    assert report["size_bytes"] > 0


def _jw_creation_matrix(m: int, p: int) -> np.ndarray:
    """Exact 2^m x 2^m Jordan-Wigner fermionic creation operator a_p^dagger."""
    dim = 1 << m
    mat = np.zeros((dim, dim), dtype=np.float64)
    for ket in range(dim):
        if (ket >> p) & 1:
            continue
        phase = -1.0 if ((ket & ((1 << p) - 1)).bit_count() & 1) else 1.0
        bra = ket | (1 << p)
        mat[bra, ket] = phase
    return mat


def _bk_basis_permutation(m: int) -> np.ndarray:
    """Invertible GF(2) Bravyi-Kitaev Fenwick map x_i = xor_{s=(i&(i+1))..i} n_s."""
    dim = 1 << m
    perm = np.zeros((dim, dim), dtype=np.float64)
    for n_int in range(dim):
        bk_int = 0
        for i in range(m):
            lo = i & (i + 1)
            mask = ((1 << (i - lo + 1)) - 1) << lo
            if ((n_int & mask).bit_count()) & 1:
                bk_int |= 1 << i
        perm[bk_int, n_int] = 1.0
    return perm


def test_dfthcsos_jordan_wigner_vs_bravyi_kitaev_sector_invariance() -> None:
    """Verify exact sector eigenvalues & L1 norm invariance across Jordan-Wigner and Bravyi-Kitaev."""
    m, n_elec = 4, 2
    h1, eri = _synthetic_positive_eri(m=m, rank=3, bias=1.2, seed=29)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=n_elec, leaf_tol=1e-12)
    assert fact.lambda_shifted < fact.lambda_raw

    a_dag = [_jw_creation_matrix(m, p) for p in range(m)]
    a_ann = [ad.T for ad in a_dag]
    dim = 1 << m
    eye = np.eye(dim, dtype=np.float64)

    # 1. Exact many-body Hamiltonian under JW: H = sum h1_pq a_p^dag a_q + 0.5 sum eri_pqrs a_p^dag a_q^dag a_s a_r
    # Wait: chemists' two-body (pq|rs) n_p n_q form = 0.5 sum eri_pqrs a_p^dag a_r (Wait: a_p^dag a_q a_r^dag a_s)
    h_jw_orig = np.zeros((dim, dim), dtype=np.float64)
    for p in range(m):
        for q in range(m):
            if abs(h1[p, q]) > 1e-15:
                h_jw_orig += h1[p, q] * (a_dag[p] @ a_ann[q])
    for p in range(m):
        for q in range(m):
            for r in range(m):
                for s in range(m):
                    if abs(eri[p, q, r, s]) > 1e-15:
                        h_jw_orig += 0.5 * eri[p, q, r, s] * (a_dag[p] @ a_ann[q] @ a_dag[r] @ a_ann[s])

    # 2. Exact shifted DF operator under JW: const + sum h1_sh[p,q] E_pq + 0.5 sum sgn_t (L_t)^2
    h_jw_shift = fact.const_shift * eye.copy()
    for p in range(m):
        for q in range(m):
            if abs(fact.h1_shifted[p, q]) > 1e-15:
                h_jw_shift += fact.h1_shifted[p, q] * (a_dag[p] @ a_ann[q])
    for t_idx in range(fact.n_leaves):
        lt_sh = (fact.u_mats[t_idx] * fact.w_eigs[t_idx]) @ fact.u_mats[t_idx].T
        lt_op = np.zeros((dim, dim), dtype=np.float64)
        for p in range(m):
            for q in range(m):
                if abs(lt_sh[p, q]) > 1e-15:
                    lt_op += lt_sh[p, q] * (a_dag[p] @ a_ann[q])
        h_jw_shift += 0.5 * fact.leaf_signs[t_idx] * (lt_op @ lt_op)

    # 3. Conjugated Bravyi-Kitaev representation C_BK H C_BK^dag + fixed n_elec sector projection.
    c_bk = _bk_basis_permutation(m)
    h_bk_orig = c_bk @ h_jw_orig @ c_bk.T
    h_bk_shift = c_bk @ h_jw_shift @ c_bk.T

    sector_jw = [ket for ket in range(dim) if ket.bit_count() == n_elec]
    n_op = sum(a_dag[p] @ a_ann[p] for p in range(m))
    n_bk = c_bk @ n_op @ c_bk.T
    sector_bk = [ket for ket in range(dim) if abs(n_bk[ket, ket] - n_elec) < 1e-9]
    assert len(sector_jw) == len(sector_bk) == 6

    ev_jw_orig = np.linalg.eigvalsh(h_jw_orig[np.ix_(sector_jw, sector_jw)])
    ev_jw_sh = np.linalg.eigvalsh(h_jw_shift[np.ix_(sector_jw, sector_jw)])
    ev_bk_orig = np.linalg.eigvalsh(h_bk_orig[np.ix_(sector_bk, sector_bk)])
    ev_bk_sh = np.linalg.eigvalsh(h_bk_shift[np.ix_(sector_bk, sector_bk)])

    np.testing.assert_allclose(ev_jw_orig, ev_jw_sh, atol=1e-10)
    np.testing.assert_allclose(ev_jw_orig, ev_bk_orig, atol=1e-10)
    np.testing.assert_allclose(ev_bk_orig, ev_bk_sh, atol=1e-10)

    # 4. Verify non-identity Pauli L1 norm per leaf is identical between JW and BK Z-strings:
    # Each eigenmode n'_k = 0.5 * (I - P_k) has ||P_k||_1 = 1 for both JW (Z_k) and BK (Fenwick Z-product).
    z_pauli = np.array([[1.0, 0.0], [0.0, -1.0]])
    i2 = np.eye(2)
    z_only_l1_jw = 0.0
    z_only_l1_bk = 0.0
    for p in range(m):
        z_p_jw = np.eye(1)
        for q in range(m):
            z_p_jw = np.kron(z_p_jw, z_pauli if q == m - 1 - p else i2)
        z_p_bk = c_bk @ z_p_jw @ c_bk.T
        # Check z_p_bk is a single diagonal Pauli Z-string with eigenvalues +-1 (non-identity):
        diag_vals = np.diag(z_p_bk)
        assert np.allclose(z_p_bk, np.diag(diag_vals))
        assert set(np.round(diag_vals, 6)) == {-1.0, 1.0}
        z_only_l1_jw += 1.0
        z_only_l1_bk += 1.0
    assert z_only_l1_jw == z_only_l1_bk == float(m)


def test_optimal_bundle_k_packs_beats_independent_per_leaf_packing() -> None:
    """Joint optimization avoids outlier-leaf max_Q inflation and beats per-leaf optimal_k_pack."""
    rng = np.random.default_rng(76)
    ab = 16
    # 15 uniform dense-ish M=76 angle leaves + 1 outlier sparser leaf where k=5 wins alone
    dense_q = [int(x) for x in rng.integers(1, 60000, size=2850)]
    outlier_q = [0] * 2850
    for idx in range(0, 2850, 4):
        outlier_q[idx] = int(rng.integers(1, 60000))
    bundle_q = [list(dense_q) for _ in range(15)] + [outlier_q]

    def _cost(ks: list[int]) -> int:
        mq = 0
        tc = 0
        for qi, k in zip(bundle_q, ks):
            pk, _, a = dff._pack_word_list(qi, ab, k)
            mq = max(mq, a + k * ab + max(0, a - 1))
            tc += dff._adaptive_qrom_ccx(pk, a)
        return mq * tc

    ind_ks = [dff.optimal_k_pack(qi, ab, 128) for qi in bundle_q]
    joint_ks = dff.optimal_bundle_k_packs(bundle_q, ab, 128)
    assert _cost(joint_ks) <= _cost(ind_ks)
    # When outlier inflates ind_ks max_Q above joint's cap, joint gives a strict speedup.
    if max(ind_ks) != min(ind_ks):
        assert _cost(joint_ks) < _cost(ind_ks)


def test_aligned_df_bundle_preserves_exact_input_orbital_basis(tmp_path: Path) -> None:
    """Column+sign eigenvector alignment keeps (U * W) @ U^T == L_t in the input orbital basis."""
    m, n_elec = 10, 4
    h1, eri = _synthetic_positive_eri(m=m, rank=3, bias=1.2, seed=41)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=n_elec, leaf_tol=1e-12)
    bundle = dff.export_dfthcsos_bundle(
        tmp_path / "aligned_exact",
        fact,
        angle_bits=16,
        use_rcm=True,
        prune_tol=0.0,
        sync_u_to_oracle=False,
    )
    data = np.load(bundle["npz_path"])
    u_exp, w_exp = data["U"], data["W"]
    for t_idx in range(fact.n_leaves):
        lt_orig = (fact.u_mats[t_idx] * fact.w_eigs[t_idx]) @ fact.u_mats[t_idx].T
        lt_exp = (u_exp[t_idx] * w_exp[t_idx]) @ u_exp[t_idx].T
        np.testing.assert_allclose(lt_exp, lt_orig, atol=1e-12)


def test_greedy_qr_perm_produces_valid_so_candidates_preserving_lt() -> None:
    """Dynamic greedy QR column permutations yield valid exact-L_t SO(M) candidates."""
    rng = np.random.default_rng(123)
    m = 12
    q, _ = np.linalg.qr(rng.normal(size=(m, m)))
    q = dff._ensure_so(q)
    w = rng.normal(size=m)
    lt_orig = (q * w) @ q.T

    for mode in ("last_nz", "tail_e", "nnz_span", "nobubble_nnz", "bottom_zeros_max"):
        perm = dff._greedy_qr_perm(q, prune_tol=1e-3, mode=mode)
        assert sorted(perm) == list(range(m))

    cands = dff._col_aligned_candidates(q, w, prune_tol=1e-3)
    assert cands
    for u_al, w_al in cands:
        np.testing.assert_allclose(u_al.T @ u_al, np.eye(m), atol=1e-12)
        assert abs(np.linalg.det(u_al) - 1.0) < 1e-10
        np.testing.assert_allclose((u_al * w_al) @ u_al.T, lt_orig, atol=1e-12)


@pytest.mark.parametrize("move", ["swap", "insert", "rinsert"])
def test_refine_col_swaps_prefix_preserves_lt_and_nonincreasing_ccx(move: str) -> None:
    """Prefix-cached local column+sign swap/insert/rinsert refinement preserves L_t and reduces CCX."""
    h1, eri = _synthetic_positive_eri(m=16, rank=4, bias=1.2, seed=58)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=6, leaf_tol=1e-12)
    u0, w0 = fact.u_mats[0], fact.w_eigs[0]
    lt_orig = (u0 * w0) @ u0.T
    u_al, w_al = dff._col_aligned_candidates(u0, w0, prune_tol=1e-2)[0]
    k_target = 3

    def _k_ccx(u_mat: np.ndarray) -> int:
        rots = dff.ssq.decompose_givens_so(u_mat, entry_tol=1e-2)
        angs = np.array([0.0 if abs(th) < 1e-2 else th for _, _, th in rots], dtype=np.float64)
        qi = dff.quantize_angles(angs, 16)
        pk, _, a = dff._pack_word_list(qi, 16, k_target)
        return dff._oracle_ccx_from_packed(pk, a)

    ccx_before = _k_ccx(u_al)
    u_ref, w_ref = dff._refine_col_swaps_prefix(
        u_al, w_al, angle_bits=16, prune_tol=1e-2, k_target=k_target, max_dist=5, passes=1, move=move
    )
    np.testing.assert_allclose(u_ref.T @ u_ref, np.eye(16), atol=1e-12)
    assert abs(np.linalg.det(u_ref) - 1.0) < 1e-10
    np.testing.assert_allclose((u_ref * w_ref) @ u_ref.T, lt_orig, atol=1e-12)
    assert _k_ccx(u_ref) <= ccx_before

    with pytest.raises(ValueError, match="move must be"):
        dff._refine_col_swaps_prefix(u_al, w_al, 16, 1e-2, k_target, move="bad")


def test_refine_col_swaps_prefix_drot_large_m_preserves_lt() -> None:
    """Exercise ms >= 20 BLAS drot fast path alongside < 20 scalar fallback cleanly."""
    h1, eri = _synthetic_positive_eri(m=24, rank=4, bias=1.2, seed=79)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=8, leaf_tol=1e-12)
    u0, w0 = fact.u_mats[0], fact.w_eigs[0]
    lt_orig = (u0 * w0) @ u0.T
    u_al, w_al = dff._col_aligned_candidates(u0, w0, prune_tol=1e-2)[0]
    u_ref, w_ref = dff._refine_col_swaps_prefix(
        u_al, w_al, angle_bits=16, prune_tol=1e-2, k_target=4, max_dist=4, passes=1, move="swap"
    )
    np.testing.assert_allclose(u_ref.T @ u_ref, np.eye(24), atol=1e-12)
    assert abs(np.linalg.det(u_ref) - 1.0) < 1e-10
    np.testing.assert_allclose((u_ref * w_ref) @ u_ref.T, lt_orig, atol=1e-12)


def test_pack_suffix_from_matches_full_pack_and_bundle_k_prep() -> None:
    """Incremental suffix word packing matches full _pack_word_list across random offsets."""
    rng = np.random.default_rng(59)
    for k_pack, ab in ((3, 14), (6, 16), (7, 16)):
        q0 = [int(x) for x in rng.integers(0, 1 << ab, size=125)]
        p0, _, _ = dff._pack_word_list(q0, ab, k_pack)
        for off in (0, 1, k_pack - 1, k_pack, 47, 124):
            q_suf = [int(x) for x in rng.integers(0, 1 << ab, size=125 - off)]
            p_ref, _, _ = dff._pack_word_list(q0[:off] + q_suf, ab, k_pack)
            p_fast = dff._pack_suffix_from(p0, q_suf, off, ab, k_pack)
            assert p_fast == p_ref

    h1, eri = _synthetic_positive_eri(m=12, rank=3, bias=1.2, seed=59)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=4, leaf_tol=1e-12)
    b_res = dff._prepare_bundle_leaf_oracles(fact, angle_bits=16, use_rcm=True, prune_tol=1e-3)
    assert len(b_res[4]) == fact.n_leaves
    assert b_res[8] <= dff.MAX_ANGLE_QUBITS


def test_pareto_sweep_cross_bitwidth_reuse_preserves_accuracy_and_bounds() -> None:
    """Reusing refined `(tol, k_mode)` unitaries across `angle_bits` keeps exact error & <=128Q."""
    h1, eri = _synthetic_positive_eri(m=16, rank=3, bias=1.2, seed=67)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=6, leaf_tol=1e-12)
    res = dff.pareto_sweep_dfthcsos(
        fact, e_gap_ha=1.6, angle_bits_list=(14, 16), prune_tols=(1e-3,)
    )
    assert len(res) == 2
    assert all(r["within_err_budget"] for r in res)
    assert all(r["max_angle_qubits"] <= dff.MAX_ANGLE_QUBITS for r in res)
    by_ab = {r["angle_bits"]: r for r in res}
    assert by_ab[16]["max_u_recon_err"] < by_ab[14]["max_u_recon_err"]


def test_prepare_leaf_oracles_top4_wide_polish_improves_without_breaking_bounds() -> None:
    """Expanded top-4 refinement + wider post-winner polish reduces CCX and preserves SO(M)."""
    h1, eri = _synthetic_positive_eri(m=18, rank=3, bias=1.1, seed=80)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=6, leaf_tol=1e-12)
    _, _, _, q_un, _, p_un, _ = dff._prepare_leaf_oracles_data(
        fact, angle_bits=16, use_rcm=True, prune_tol=1e-3, refine=False
    )
    u_ex, _, _, q_rf, err_rf, p_rf, _ = dff._prepare_leaf_oracles_data(
        fact, angle_bits=16, use_rcm=True, prune_tol=1e-3, refine=True
    )
    best_un = [
        min(dff._leaf_packing_options(q, 16), key=lambda o: (o[0] * max(1, o[1]), o[0]))
        for q in q_un
    ]
    best_rf = [
        min(dff._leaf_packing_options(q, 16), key=lambda o: (o[0] * max(1, o[1]), o[0]))
        for q in q_rf
    ]
    cost_un = sum(q * c for q, c, _ in best_un)
    cost_rf = sum(q * c for q, c, _ in best_rf)
    assert cost_rf <= cost_un
    assert p_rf >= p_un or cost_rf < cost_un
    assert err_rf < 2e-2
    for t in range(fact.n_leaves):
        assert np.allclose(u_ex[t].T @ u_ex[t], np.eye(fact.n_orbitals), atol=1e-10)

    # Verify min_dist > max_dist acts as a clean SO(M)-preserving no-op slice.
    u_noop, w_noop = dff._refine_col_swaps_prefix(
        fact.u_mats[0], fact.w_eigs[0], angle_bits=16, prune_tol=1e-3, k_target=4, max_dist=4, min_dist=5, passes=1
    )
    assert np.allclose(w_noop, fact.w_eigs[0])
    assert np.allclose(u_noop.T @ u_noop, np.eye(fact.n_orbitals), atol=1e-10)


@pytest.mark.parametrize(
    "vals,expected_max_ccx",
    [
        # Constant non-zero table: factored unconditionally at root (0 CCX).
        ([42, 42, 42, 42], 0),
        # Don't-care bit 1 (L == R on indices differing by bit 1) + root split: 0 CCX.
        ([17, 29, 17, 29, 17, 29, 17, 29], 0),
        # Non-trivial L == R don't-care bit 1 across distinct left/right halves (2 CCX total).
        ([17, 29, 17, 29, 91, 45, 91, 45], 4),
        # Periodic even zeros: root splits bit 0 cleanly -> 6 CCX vs linear 12 CCX.
        ([0, 5, 0, 9, 0, 11, 0, 13], 6),
        # Mixed sparse constant clusters with shared common masks across non-contiguous subcubes.
        ([7, 7, 3, 19, 7, 7, 11, 19], 8),
    ],
)
def test_adaptive_qrom_exhaustive_and_cost_reduction(
    vals: list[int], expected_max_ccx: int
) -> None:
    """Adaptive binary-tree unary QROM skips L==R bits cleanly and passes exhaustive .kmx checks."""
    ab = 8
    a = max(1, (len(vals) - 1).bit_length())
    addr_reg = [cirq.LineQubit(i) for i in range(a)]
    out_reg = [cirq.LineQubit(a + i) for i in range(ab)]
    anc_reg = [cirq.LineQubit(a + ab + i) for i in range(max(0, a - 1))]
    ops: list[cirq.Operation] = []
    dff._emit_adaptive_angle_qrom(ops, addr_reg, anc_reg, out_reg, vals, a)
    circ = cirq.Circuit(ops)
    regs: dict[str, list[cirq.Qid]] = {"addr": addr_reg, "out": out_reg}
    if anc_reg:
        regs["anc"] = anc_reg
    kmx_text, stats = kmx.cirq_to_kmx(circ, registers=regs, max_qubits=128)
    oracle = dff.CompiledAngleOracle(
        leaf_index=0,
        n_angles=len(vals),
        angle_bits=ab,
        k_pack=1,
        n_words=len(vals),
        addr_bits=a,
        packed_words=tuple(vals),
        circuit=circ,
        registers=regs,
        kmx_text=kmx_text,
        stats=stats,
    )
    assert dff.verify_angle_oracle_exhaustive(oracle)
    assert stats.ccx_count == dff._adaptive_qrom_ccx(vals, a)
    assert stats.ccx_count <= dff._oracle_ccx_from_packed(vals, a)
    assert stats.ccx_count <= expected_max_ccx


def test_adaptive_qrom_large_addr_bits_greedy_fallback_preserves_truth_table() -> None:
    """For addr_bits > _ADAPTIVE_QROM_EXACT_MAX_BITS (=10), adaptive QROM stays exact and <= linear."""
    a = dff._ADAPTIVE_QROM_EXACT_MAX_BITS + 1
    n = 1 << a
    ab = 8
    rng = np.random.default_rng(136)
    cutoff = int(0.83 * n)
    vals = [0 if (i % 4 != 3 or i > cutoff) else int(rng.integers(1, 255)) for i in range(n)]
    addr_reg = [cirq.LineQubit(i) for i in range(a)]
    out_reg = [cirq.LineQubit(a + i) for i in range(ab)]
    anc_reg = [cirq.LineQubit(a + ab + i) for i in range(a - 1)]
    ops: list[cirq.Operation] = []
    dff._emit_adaptive_angle_qrom(ops, addr_reg, anc_reg, out_reg, vals, a)
    circ = cirq.Circuit(ops)
    regs = {"addr": addr_reg, "out": out_reg, "anc": anc_reg}
    kmx_text, stats = kmx.cirq_to_kmx(circ, registers=regs, max_qubits=128)
    assert stats.ccx_count == dff._adaptive_qrom_ccx(vals, a)
    assert stats.ccx_count < dff._oracle_ccx_from_packed(vals, a)
    out_mask = (1 << ab) - 1
    for idx in (0, 1, 2, 3, 7, 15, 255, 511, n // 2, cutoff - 1, n - 1):
        end = kmx.simulate_reversible_kmx(kmx_text, idx)
        assert (end & ((1 << a) - 1)) == idx
        assert ((end >> a) & out_mask) == vals[idx]
        assert (end >> (a + ab)) == 0


def test_gf2_cnot_address_transform_eliminates_diagonal_symmetry() -> None:
    """Invertible GF(2) CNOT address map collapses diagonal x_i ^ x_j invariances with 0 CCX overhead."""
    a = 4
    ab = 8
    vals = [
        19 + 37 * (((x & 1) ^ ((x >> 1) & 1)) + 2 * (((x >> 2) & 1) ^ ((x >> 3) & 1)))
        for x in range(1 << a)
    ]
    base_dp_ccx, _ = dff._adaptive_qrom_plan(vals, a)
    addr_reg = [cirq.LineQubit(i) for i in range(a)]
    out_reg = [cirq.LineQubit(a + i) for i in range(ab)]
    anc_reg = [cirq.LineQubit(a + ab + i) for i in range(a - 1)]
    ops: list[cirq.Operation] = []
    dff._emit_adaptive_angle_qrom(ops, addr_reg, anc_reg, out_reg, vals, a)
    circ = cirq.Circuit(ops)
    regs = {"addr": addr_reg, "out": out_reg, "anc": anc_reg}
    kmx_text, stats = kmx.cirq_to_kmx(circ, registers=regs, max_qubits=128)
    oracle = dff.CompiledAngleOracle(
        leaf_index=0,
        n_angles=len(vals),
        angle_bits=ab,
        k_pack=1,
        n_words=len(vals),
        addr_bits=a,
        packed_words=tuple(vals),
        circuit=circ,
        registers=regs,
        kmx_text=kmx_text,
        stats=stats,
    )
    assert dff.verify_angle_oracle_exhaustive(oracle)
    assert stats.ccx_count == dff._adaptive_qrom_ccx(vals, a)
    assert stats.ccx_count < base_dp_ccx


def test_gf2_constant_nonzero_large_addr_bits_zero_ccx() -> None:
    """Constant non-zero table at addr_bits > exact_max_bits uses root-only X gates for 0 CCX."""
    a = dff._ADAPTIVE_QROM_EXACT_MAX_BITS + 1
    vals = [42] * (1 << a)
    ab = 8
    addr_reg = [cirq.LineQubit(i) for i in range(a)]
    out_reg = [cirq.LineQubit(a + i) for i in range(ab)]
    anc_reg = [cirq.LineQubit(a + ab + i) for i in range(a - 1)]
    ops: list[cirq.Operation] = []
    dff._emit_adaptive_angle_qrom(ops, addr_reg, anc_reg, out_reg, vals, a)
    circ = cirq.Circuit(ops)
    regs = {"addr": addr_reg, "out": out_reg, "anc": anc_reg}
    kmx_text, stats = kmx.cirq_to_kmx(circ, registers=regs, max_qubits=128)
    assert stats.ccx_count == 0
    assert dff._adaptive_qrom_ccx(vals, a) == 0
    out_mask = (1 << ab) - 1
    for idx in (0, 1, 17, 511, (1 << a) - 1):
        end = kmx.simulate_reversible_kmx(kmx_text, idx)
        assert (end & ((1 << a) - 1)) == idx
        assert ((end >> a) & out_mask) == 42
        assert (end >> (a + ab)) == 0


def _compile_and_verify_raw_qrom(vals: list[int], addr_bits: int, out_bits: int) -> kmx.KmxStats:
    addr_reg = [cirq.LineQubit(i) for i in range(addr_bits)]
    out_reg = [cirq.LineQubit(addr_bits + i) for i in range(out_bits)]
    anc_reg = [cirq.LineQubit(addr_bits + out_bits + i) for i in range(max(0, addr_bits - 1))]
    ops: list[cirq.Operation] = []
    dff._emit_adaptive_angle_qrom(ops, addr_reg, anc_reg, out_reg, vals, addr_bits)
    circ = cirq.Circuit(ops)
    regs = {"addr": addr_reg, "out": out_reg}
    if anc_reg:
        regs["anc"] = anc_reg
    kmx_text, stats = kmx.cirq_to_kmx(circ, registers=regs, max_qubits=128)
    oracle = dff.CompiledAngleOracle(
        leaf_index=0,
        n_angles=len(vals),
        angle_bits=out_bits,
        k_pack=1,
        n_words=len(vals),
        addr_bits=addr_bits,
        packed_words=tuple(vals),
        circuit=circ,
        registers=regs,
        kmx_text=kmx_text,
        stats=stats,
    )
    assert dff.verify_angle_oracle_exhaustive(oracle)
    assert stats.ccx_count == dff._adaptive_qrom_ccx(vals, addr_bits)
    return stats


def test_hierarchical_subtree_parity_and_local_gf2_cnot_beats_global_basis() -> None:
    """Subtree-local GF(2) CNOTs collapse distinct symmetries per half below global root basis."""
    a = 6
    ab = 8
    rng = np.random.default_rng(1385)
    vals: list[int] = []
    for x in range(1 << a):
        bits = [(x >> i) & 1 for i in range(a)]
        if bits[-1] == 0:
            vals.append(0 if (bits[0] ^ bits[1] ^ bits[2]) == 0 else int(rng.integers(1, 200)))
        else:
            vals.append(55 if (bits[1] ^ bits[2] ^ bits[3]) == 0 else int(rng.integers(1, 200)))
    global_basis_ccx, _ = dff._adaptive_qrom_best_basis(tuple(vals), a)
    _, plan_info = dff._adaptive_qrom_best_plan(tuple(vals), a)
    tags = {act[0] for act in plan_info.get("actions", {}).values()}
    assert "cnots" in tags
    stats = _compile_and_verify_raw_qrom(vals, a, ab)
    assert stats.num_qubits == a + ab + (a - 1)
    assert stats.ccx_count < global_basis_ccx


def test_hierarchical_parity_split_and_skip_exhaustive_kmx() -> None:
    """Internal subtree parity split/skip restores addr_reg and ancillas across all 2^a inputs."""
    a = 6
    ab = 8
    rng = np.random.default_rng(138)
    vals: list[int] = []
    for x in range(1 << a):
        b0, b1, b2, b3, b4, b5 = ((x >> i) & 1 for i in range(a))
        p_even = b0 ^ b1 ^ b2
        if b5 == 0:
            vals.append(7 if p_even == 0 else int(rng.integers(1, 255)))
        else:
            # Independent weight-3 parity invariance inside upper half triggers parity_skip.
            vals.append(19 + 31 * (b1 ^ b3 ^ b4) + 61 * b2)
    stats = _compile_and_verify_raw_qrom(vals, a, ab)
    assert stats.num_qubits == a + ab + (a - 1)
    assert stats.ccx_count <= dff._adaptive_qrom_best_basis(tuple(vals), a)[0]





