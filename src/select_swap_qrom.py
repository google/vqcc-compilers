#!/usr/bin/env python3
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

"""SelectSwap (lambda-copy) QROM T*Q optimizer for Task 1 (1/sqrt(x)) & Task 3 (FeMoCo).

Implements Low-Kliuchnikov-Schaeffer (arXiv:1812.00954) SelectSwap QROM tradeoffs:
  - Given N table entries of width b bits, partition into ceil(N / lam) super-entries of
    width lam * b, then route the selected word via a (lam - 1) * b Fredkin CSWAP tree.
  - Minimizes TOTAL circuit metric (base_toff + t_qrom(lam)) * (base_qubits + q_extra(lam))
    rather than Toffoli count alone, showing cleanly when T*Q favors lam > 1 vs unary lam = 1.
  - Includes a live numerical Givens-rotation decomposition verifier for Task 3 (FeMoCo
    double-factorized orthogonal basis rotations U in SO(M)) to ground angle bit-width beta.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee


@dataclass(frozen=True)
class SelectSwapResult:
    label: str
    n_entries: int
    out_bits: int
    uncompute_mode: str
    lam: int
    qrom_compute_toff: int
    qrom_uncompute_toff: int
    qrom_extra_qubits: int
    total_toff: int
    total_qubits: int
    tq_product: int
    baseline_lam1_tq: int
    speedup_vs_lam1: float
    chunk_k: int = 1
    dirty_borrowed: int = 0


def select_swap_cost(
    n_entries: int,
    out_bits: int,
    lam: int,
    uncompute_mode: str = "measurement",
) -> tuple[int, int, int]:
    """Return (compute_toff, uncompute_toff, extra_qubits_vs_lam1) for power-of-2 lam."""
    if lam < 1 or (lam & (lam - 1)) != 0:
        raise ValueError(f"lam must be a positive power of 2, got {lam}")
    if n_entries < 1:
        raise ValueError(f"n_entries must be >= 1, got {n_entries}")

    eff_lam = min(lam, n_entries)
    n_super = math.ceil(n_entries / eff_lam)
    # Match unary iteration cost max(0, n_super - 2) so lam=1 matches inv_sqrt_cost_explorer.py.
    select_toff = max(0, n_super - 2) if n_super >= 2 else 0
    swap_toff = (eff_lam - 1) * out_bits
    compute_toff = select_toff + swap_toff

    if uncompute_mode == "measurement":
        # LKS measurement-based phase-fixup uncompute (1-bit parity table of size n_super,
        # optimal inner swap factor ~ sqrt(n_super)):
        uncompute_toff = 0 if n_super <= 2 else int(math.ceil(math.sqrt(n_super)))
    elif uncompute_mode == "adjoint":
        uncompute_toff = compute_toff
    else:
        raise ValueError(f"Unknown uncompute_mode: {uncompute_mode}")

    # Extra dirty/clean ancilla copies over unary lam=1 (log2(eff_lam) fewer unary ancillas).
    unary_saved = int(math.log2(eff_lam)) if eff_lam > 1 else 0
    extra_qubits = max(0, (eff_lam - 1) * out_bits - unary_saved)
    return compute_toff, uncompute_toff, extra_qubits


def optimize_select_swap_tq(
    label: str,
    n_entries: int,
    out_bits: int,
    base_toff: int,
    base_qubits: int,
    uncompute_mode: str = "measurement",
    max_lam: int = 256,
) -> SelectSwapResult:
    """Find power-of-2 lam minimizing total (base_toff + t_qrom) * (base_qubits + q_extra)."""
    c1, u1, q1 = select_swap_cost(n_entries, out_bits, 1, uncompute_mode)
    base_lam1_tq = (base_toff + c1 + u1) * (base_qubits + q1)

    best: SelectSwapResult | None = None
    lam = 1
    cap = min(max_lam, 1 << max(0, (n_entries - 1).bit_length()))
    while lam <= cap:
        ct, ut, qe = select_swap_cost(n_entries, out_bits, lam, uncompute_mode)
        tot_t = base_toff + ct + ut
        tot_q = base_qubits + qe
        tq = tot_t * tot_q
        cand = SelectSwapResult(
            label=label,
            n_entries=n_entries,
            out_bits=out_bits,
            uncompute_mode=uncompute_mode,
            lam=lam,
            qrom_compute_toff=ct,
            qrom_uncompute_toff=ut,
            qrom_extra_qubits=qe,
            total_toff=tot_t,
            total_qubits=tot_q,
            tq_product=tq,
            baseline_lam1_tq=base_lam1_tq,
            speedup_vs_lam1=base_lam1_tq / tq,
        )
        if best is None or cand.tq_product < best.tq_product:
            best = cand
        lam <<= 1
    assert best is not None
    return best


def decompose_givens_so(u: np.ndarray, entry_tol: float = 1e-15) -> list[tuple[int, int, float]]:
    """Decompose orthogonal matrix U in SO(M) into adjacent Givens rotations (i, i+1, theta)."""
    m = u.shape[0]
    work = np.array(u, dtype=np.float64, copy=True)
    rotations: list[tuple[int, int, float]] = []
    # Eliminate below diagonal column-by-column from bottom up using adjacent pairs (r-1, r).
    for col in range(m - 1):
        for row in range(m - 1, col, -1):
            a = work[row - 1, col]
            b = work[row, col]
            # Never skip when |a| >= entry_tol and a < 0: a pi rotation is needed to keep pivot > 0.
            if abs(b) < entry_tol and (a >= 0.0 or abs(a) < entry_tol):
                rotations.append((row - 1, row, 0.0))
                continue
            theta = math.atan2(b, a)
            c, s = math.cos(theta), math.sin(theta)
            top = c * work[row - 1, col:] + s * work[row, col:]
            bot = -s * work[row - 1, col:] + c * work[row, col:]
            work[row - 1, col:] = top
            work[row, col:] = bot
            rotations.append((row - 1, row, theta))
    return rotations


def reconstruct_givens_so(
    m: int,
    rotations: list[tuple[int, int, float]],
    angle_bits: int | None = None,
) -> np.ndarray:
    """Reconstruct U from adjacent Givens angles (optionally quantized to angle_bits on [-pi, pi))."""
    mat = np.eye(m, dtype=np.float64)
    step = (2.0 * math.pi) / (1 << angle_bits) if angle_bits is not None else None
    for i, j, theta in reversed(rotations):
        th = round(theta / step) * step if step is not None else theta
        c, s = math.cos(th), math.sin(th)
        row_i = c * mat[i, :] - s * mat[j, :]
        row_j = s * mat[i, :] + c * mat[j, :]
        mat[i, :] = row_i
        mat[j, :] = row_j
    return mat


def verify_givens_precision(m: int, angle_bits: int, seed: int = 2026) -> float:
    """Return spectral-norm error ||U - U_quant||_2 for a random Haar-like U in SO(M)."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((m, m)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rots = decompose_givens_so(q)
    # Match trailing sign on last diagonal entry (guaranteed +1 for SO(M) up to fp rounding).
    u_hat = reconstruct_givens_so(m, rots, angle_bits=angle_bits)
    return float(np.linalg.norm(q - u_hat, ord=2))


def _measure_pruned_so(
    u: np.ndarray, angle_bits: int, threshold: float, entry_tol: float = 1e-15
) -> tuple[float, float, int, int]:
    """Prune adjacent Givens angles with |theta| < threshold and return exact ||U - U_hat||_2."""
    rots = decompose_givens_so(u, entry_tol=entry_tol)
    pruned = [(i, j, 0.0 if abs(th) < threshold else th) for i, j, th in rots]
    kept = sum(1 for _, _, th in pruned if th != 0.0)
    u_hat = reconstruct_givens_so(u.shape[0], pruned, angle_bits=angle_bits)
    err = float(np.linalg.norm(u - u_hat, ord=2))
    return err, 1.0 - kept / len(rots), kept, len(rots)


def verify_givens_pruning(
    m: int, angle_bits: int, threshold: float, seed: int = 2026
) -> tuple[float, float, int, int]:
    """Prune adjacent Givens angles with |theta| < threshold on Haar SO(M).

    Returns (spectral_err, pruned_fraction, kept_count, total_count).
    """
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((m, m)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return _measure_pruned_so(q, angle_bits, threshold)


def reorder_so_cuthill_mckee(
    u: np.ndarray, graph_tol: float = 1e-2
) -> tuple[np.ndarray, np.ndarray]:
    """Permute orbitals u' = P u P^T via Reverse Cuthill-McKee to recover Givens band structure.

    Because det(P u P^T) = det(u) = +1 for every permutation P, reordering strictly preserves SO(M).
    Returns (u_reordered, perm).
    """
    m = u.shape[0]
    adj = (np.abs(u) + np.abs(u.T)) > graph_tol
    np.fill_diagonal(adj, False)
    perm = reverse_cuthill_mckee(csr_matrix(adj.astype(np.int8)), symmetric_mode=True)
    return u[np.ix_(perm, perm)], perm


def _generate_localized_so(m: int, xi: float, seed: int) -> np.ndarray:
    """Construct localized U = exp(K) in SO(M) with ||K||_2 = 1 and |K_{pq}| ~ exp(-|p-q|/xi)."""
    if xi <= 0:
        raise ValueError("Localization length xi must be positive.")
    rng = np.random.default_rng(seed)
    idx = np.arange(m)
    decay = np.exp(-np.abs(idx[:, None] - idx[None, :]) / xi)
    raw = rng.standard_normal((m, m)) * decay
    k_mat = 0.5 * (raw - raw.T)
    k_norm = float(np.linalg.norm(k_mat, ord=2))
    if k_norm > 0:
        k_mat = k_mat / k_norm
    return expm(k_mat)


def verify_localized_givens_pruning(
    m: int,
    xi: float,
    angle_bits: int,
    threshold: float,
    seed: int = 2026,
    entry_tol: float | None = None,
) -> tuple[float, float, int, int]:
    """Prune adjacent Givens angles on a chemically localized U = exp(K) in SO(M).

    Generates real skew-symmetric K with |K_{pq}| ~ exp(-|p - q| / xi), scaled so
    ||K||_2 = 1.0, skips tail entries below entry_tol (defaulting to threshold) before
    computing atan2 so tail noise is not turned into O(1) rotations, and returns exact
    (spectral_err, pruned_fraction, kept_count, total_count).
    """
    u = _generate_localized_so(m, xi, seed)
    tol = threshold if entry_tol is None else entry_tol
    return _measure_pruned_so(u, angle_bits, threshold, entry_tol=tol)


def verify_rcm_scrambled_givens_pruning(
    m: int,
    xi: float,
    angle_bits: int,
    threshold: float,
    seed: int = 2026,
    graph_tol: float = 1e-2,
) -> tuple[tuple[float, float, int, int], tuple[float, float, int, int]]:
    """Compare Givens pruning on randomly permuted localized SO(M) before vs after RCM reordering."""
    u_base = _generate_localized_so(m, xi, seed)
    perm_rng = np.random.default_rng(seed + 101)
    scramble = perm_rng.permutation(m)
    u_scrambled = u_base[np.ix_(scramble, scramble)]
    before = _measure_pruned_so(u_scrambled, angle_bits, threshold, entry_tol=threshold)
    u_rcm, _ = reorder_so_cuthill_mckee(u_scrambled, graph_tol=graph_tol)
    after = _measure_pruned_so(u_rcm, angle_bits, threshold, entry_tol=threshold)
    return before, after


def hwp_rotation_toffolis(n_equal_angles: int, angle_bits: int, repeat: int = 1) -> int:
    """Hamming-weight phasing (Gidney 2018, arXiv:1709.06648) Toffoli cost for n equal rotations.

    Standard: n * (angle_bits - 2) Toffolis per group (phase-gradient addition).
    HWP: compute Hamming weight of n control bits in (n - popcount(n)) Toffolis, then add into
    the phase gradient only floor(log2(n)) + 1 times (+ uncompute weight).
    For FeMoCo spin-restricted DF orbitals, every spatial Givens angle acts identically on
    spin-up and spin-down (n_equal_angles = 2), plus uncompute inside walk step.
    """
    if n_equal_angles <= 0:
        return 0
    hw_bits = int(math.floor(math.log2(n_equal_angles))) + 1
    hw_add_toff = n_equal_angles - n_equal_angles.bit_count()
    # Uncompute Hamming weight via measurement/adjoint (adjoint = hw_add_toff).
    per_group = 2 * hw_add_toff + hw_bits * max(0, angle_bits - 2)
    return repeat * per_group


def femoco_df_givens_benchmark(
    n_spatial_orbitals: int,
    n_fragments: int,
    rank_per_frag: int,
    angle_bits: int,
    uncompute_mode: str = "measurement",
    label_prefix: str = "FeMoCo-DF",
) -> SelectSwapResult:
    """First-order quantitative Task 3 benchmark: DF Givens QROM + phase-gradient rotations.

    For each of Xi = n_fragments * rank_per_frag eigenvectors, we load (n_spatial_orbitals - 1)
    Givens rotation angles (packed as a single row of width b = (N - 1) * angle_bits OR streamed
    one angle per lookup of size Xi * (N - 1) with width angle_bits). Compare BOTH layouts!
    """
    n_angles_per_vec = n_spatial_orbitals - 1
    xi = n_fragments * rank_per_frag
    # Base circuit qubits: 2*N spin-orbitals + ceil(log2(xi)) index + angle_bits phase gradient
    # + angle_bits output target + control/unary ancillas.
    idx_bits = math.ceil(math.log2(max(2, xi)))
    # Cost of executing controlled Givens rotations via phase-gradient adder (2 * angle_bits
    # Toffolis per spin-orbital pair, compute + uncompute of basis rotation inside walk step).
    rot_toff = 4 * n_angles_per_vec * (angle_bits - 2)
    base_qubits = 2 * n_spatial_orbitals + idx_bits + 2 * angle_bits + 8
    # Streamed single-vector lookup table: n_entries = xi, out_bits = angle_bits per layer
    # vs flat packed-row lookup (n_entries = xi, out_bits = n_angles_per_vec * angle_bits).
    if "streamed" in label_prefix:
        # Look up 1 angle at a time across (xi * n_angles_per_vec) entries? Better: one QROM
        # of size xi per layer amortizes across layers: n_angles_per_vec QROM calls of size xi!
        # Multiply single-layer QROM Toffolis by n_angles_per_vec directly:
        c1, u1, q1 = select_swap_cost(xi, angle_bits, 1, uncompute_mode)
        base_lam1_tq = (rot_toff + n_angles_per_vec * (c1 + u1)) * (base_qubits + q1)
        best: SelectSwapResult | None = None
        lam = 1
        while lam <= min(256, 1 << idx_bits):
            ct, ut, qe = select_swap_cost(xi, angle_bits, lam, uncompute_mode)
            tot_t = rot_toff + n_angles_per_vec * (ct + ut)
            tot_q = base_qubits + qe
            tq = tot_t * tot_q
            cand = SelectSwapResult(
                label=label_prefix,
                n_entries=xi,
                out_bits=angle_bits,
                uncompute_mode=uncompute_mode,
                lam=lam,
                qrom_compute_toff=n_angles_per_vec * ct,
                qrom_uncompute_toff=n_angles_per_vec * ut,
                qrom_extra_qubits=qe,
                total_toff=tot_t,
                total_qubits=tot_q,
                tq_product=tq,
                baseline_lam1_tq=base_lam1_tq,
                speedup_vs_lam1=base_lam1_tq / tq,
            )
            if best is None or cand.tq_product < best.tq_product:
                best = cand
            lam <<= 1
        assert best is not None
        return best

    out_bits_packed = n_angles_per_vec * angle_bits
    base_qubits_packed = 2 * n_spatial_orbitals + idx_bits + out_bits_packed + angle_bits + 8
    return optimize_select_swap_tq(
        label=label_prefix,
        n_entries=xi,
        out_bits=out_bits_packed,
        base_toff=rot_toff,
        base_qubits=base_qubits_packed,
        uncompute_mode=uncompute_mode,
        max_lam=64,
    )


def optimize_femoco_chunked_qrom(
    n_spatial_orbitals: int,
    n_fragments: int,
    rank_per_frag: int,
    angle_bits: int,
    uncompute_mode: str = "measurement",
    allow_dirty_borrow: bool = False,
    rot_toff_multiplier: float = 1.0,
    m_rot_override: int | None = None,
    label: str = "FeMoCo-chunked",
) -> SelectSwapResult:
    """Jointly optimize (chunk_k, lam) for FeMoCo DF Givens QROM on total T*Q.

    Each call loads chunk_k angles (w_chunk = chunk_k * angle_bits) across
    n_chunks = ceil(m_rot / chunk_k) QROM calls, where m_rot defaults to
    n_spatial_orbitals - 1 unless pruned/truncated via m_rot_override.
    When allow_dirty_borrow=True, borrows up to 2 * N_orb idle spin-orbital qubits
    using the exact Low-Kliuchnikov-Schaeffer dirty-qubit toggle cost
    (2 * SELECT + 4 * SWAP when dirty qubits are borrowed).
    """
    m_rot = (n_spatial_orbitals - 1) if m_rot_override is None else m_rot_override
    if m_rot <= 0:
        raise ValueError("m_rot must be positive.")
    xi = n_fragments * rank_per_frag
    idx_bits = math.ceil(math.log2(max(2, xi)))
    rot_toff = int(round(rot_toff_multiplier * 4 * m_rot * (angle_bits - 2)))
    fixed_qubits = 2 * n_spatial_orbitals + idx_bits + angle_bits + 8
    idle_dirty_cap = 2 * n_spatial_orbitals if allow_dirty_borrow else 0

    # Reference: streamed unary (k=1, lam=1).
    c1, u1, _ = select_swap_cost(xi, angle_bits, 1, uncompute_mode)
    streamed_lam1_tq = (rot_toff + m_rot * (c1 + u1)) * (fixed_qubits + angle_bits)

    best: SelectSwapResult | None = None
    max_lam = min(256, 1 << idx_bits)
    # Only minimal k per distinct n_chunks = ceil(m_rot / k) can be optimal!
    seen_chunks: set[int] = set()
    for k in range(1, m_rot + 1):
        n_chunks = math.ceil(m_rot / k)
        if n_chunks in seen_chunks:
            continue
        seen_chunks.add(n_chunks)
        w_chunk = k * angle_bits
        q_chunk_base = fixed_qubits + w_chunk
        lam = 1
        while lam <= max_lam:
            eff_lam = min(lam, xi)
            n_super = math.ceil(xi / eff_lam)
            sel_t = max(0, n_super - 2) if n_super >= 2 else 0
            swap_t = (eff_lam - 1) * w_chunk
            unary_saved = int(math.log2(eff_lam)) if eff_lam > 1 else 0
            raw_extra = max(0, swap_t - unary_saved)

            if allow_dirty_borrow and eff_lam > 1 and idle_dirty_cap > 0:
                borrowed = min(raw_extra, idle_dirty_cap)
                # Exact LKS Fig. 2 dirty-ancilla toggle restores dirty qubits without measurement.
                ct = 2 * sel_t + 4 * swap_t
                ut = 0 if uncompute_mode == "measurement" else ct
                qe = raw_extra - borrowed
            else:
                borrowed = 0
                ct = sel_t + swap_t
                if uncompute_mode == "measurement":
                    ut = 0 if n_super <= 2 else int(math.ceil(math.sqrt(n_super)))
                else:
                    ut = ct
                qe = raw_extra

            tot_t = rot_toff + n_chunks * (ct + ut)
            tot_q = q_chunk_base + qe
            tq = tot_t * tot_q
            cand = SelectSwapResult(
                label=label,
                n_entries=xi,
                out_bits=w_chunk,
                uncompute_mode=uncompute_mode,
                lam=lam,
                qrom_compute_toff=n_chunks * ct,
                qrom_uncompute_toff=n_chunks * ut,
                qrom_extra_qubits=qe,
                total_toff=tot_t,
                total_qubits=tot_q,
                tq_product=tq,
                baseline_lam1_tq=streamed_lam1_tq,
                speedup_vs_lam1=streamed_lam1_tq / tq,
                chunk_k=k,
                dirty_borrowed=borrowed,
            )
            if best is None or cand.tq_product < best.tq_product:
                best = cand
            lam <<= 1
    assert best is not None
    return best


def spin_orbital_localized_rcm_pareto(
    n_spatial_orbitals: int,
    n_fragments: int,
    rank_per_frag: int,
    angle_bits: int,
    xi: float = 2.0,
    threshold: float = 1e-4,
    n_equal_angles: int = 2,
    use_hwp: bool = False,
    seed: int = 2026,
    label: str = "SpinOrbital-RCM",
) -> dict[str, object]:
    """Compare dense vs scrambled vs RCM-localized DF QROM+rotation T*Q across FeMoCo active spaces.

    Standard spin-restricted phasing costs n_equal_angles * (angle_bits - 2) Toffolis per
    rotation group; HWP reduces this only when n_equal_angles >= 3 (0.93x worse at n_eq=2).
    """
    std_per_group = n_equal_angles * max(1, angle_bits - 2)
    rot_mult = (
        hwp_rotation_toffolis(n_equal_angles, angle_bits) / std_per_group
        if use_hwp
        else 1.0
    )
    m_dense = n_spatial_orbitals - 1
    dense = optimize_femoco_chunked_qrom(
        n_spatial_orbitals, n_fragments, rank_per_frag, angle_bits,
        rot_toff_multiplier=1.0, label=f"{label}-dense",
    )
    (_, _, kept_s, tot), (err_r, pruned_r, kept_r, _) = verify_rcm_scrambled_givens_pruning(
        n_spatial_orbitals, xi=xi, angle_bits=angle_bits, threshold=threshold, seed=seed
    )
    m_scram = max(1, round(m_dense * (kept_s / tot)))
    m_rcm = max(1, round(m_dense * (kept_r / tot)))
    scram = optimize_femoco_chunked_qrom(
        n_spatial_orbitals, n_fragments, rank_per_frag, angle_bits,
        rot_toff_multiplier=rot_mult, m_rot_override=m_scram, label=f"{label}-scram",
    )
    rcm = optimize_femoco_chunked_qrom(
        n_spatial_orbitals, n_fragments, rank_per_frag, angle_bits,
        rot_toff_multiplier=rot_mult, m_rot_override=m_rcm, label=f"{label}-rcm",
    )
    return {
        "n_spin_orbitals": 2 * n_spatial_orbitals,
        "rot_mult": rot_mult,
        "pruned_rcm_pct": round(pruned_r * 100.0, 2),
        "err_rcm": err_r,
        "m_rot_rcm": m_rcm,
        "dense_tq": dense.tq_product,
        "scrambled_tq": scram.tq_product,
        "rcm_tq": rcm.tq_product,
        "vs_dense": dense.tq_product / rcm.tq_product,
        "vs_scrambled": scram.tq_product / rcm.tq_product,
        "rcm_result": rcm,
    }


def run_suite() -> list[SelectSwapResult]:
    """Run SelectSwap optimization across our verified Task 1 winners + Task 3 FeMoCo configs."""
    rows: list[SelectSwapResult] = []
    # Reference Task 1 baselines (base_toff = total_toff - lam1_qrom):
    # 16b: octave_trunc_d1_a7_g2 -> n=128, coeff_bits=36, total_t=726 (qrom=138, mult=588), q=85
    # 20b: octave_trunc_d1_a9_g2 -> n=512, coeff_bits=42, total_t=1333 (qrom=533, mult=800), q=101
    # 24b: uniform_trunc_d2_a8_g1 -> n=256, coeff_bits=65, total_t=2270 (qrom=270, mult=2000), q=129
    task1_specs = [
        ("T1-16b-oct-d1-a7-g2", 128, 36, 588, 85),
        ("T1-20b-oct-d1-a9-g2", 512, 42, 800, 101),
        ("T1-24b-uni-d2-a8-g1", 256, 65, 2000, 129),
    ]
    for label, n_bins, w_out, t_mult, q_base in task1_specs:
        for mode in ("measurement", "adjoint"):
            rows.append(
                optimize_select_swap_tq(
                    label=f"{label}[{mode[:4]}]",
                    n_entries=n_bins,
                    out_bits=w_out,
                    base_toff=t_mult,
                    base_qubits=q_base,
                    uncompute_mode=mode,
                )
            )

    # Task 3 FeMoCo Double-Factorized (Reiher N=54 active space & Li N=76 active space).
    for name, n_orb, n_frag, rank, beta in (
        ("T3-FeMoCo54-streamed", 54, 360, 18, 16),
        ("T3-FeMoCo54-packed", 54, 360, 18, 16),
        ("T3-FeMoCo76-streamed", 76, 394, 36, 18),
        ("T3-FeMoCo76-packed", 76, 394, 36, 18),
    ):
        rows.append(
            femoco_df_givens_benchmark(
                n_spatial_orbitals=n_orb,
                n_fragments=n_frag,
                rank_per_frag=rank,
                angle_bits=beta,
                uncompute_mode="measurement",
                label_prefix=name,
            )
        )
    # Joint (chunk_k, lam) optimization with clean vs LKS dirty-qubit borrowing.
    for tag, n_orb, n_frag, rank, beta in (
        ("T3-FeMoCo54", 54, 360, 18, 16),
        ("T3-FeMoCo76", 76, 394, 36, 18),
    ):
        for dirty in (False, True):
            suffix = "dirty" if dirty else "clean"
            rows.append(
                optimize_femoco_chunked_qrom(
                    n_spatial_orbitals=n_orb,
                    n_fragments=n_frag,
                    rank_per_frag=rank,
                    angle_bits=beta,
                    uncompute_mode="measurement",
                    allow_dirty_borrow=dirty,
                    label=f"{tag}-chunk[{suffix}]",
                )
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    rows = run_suite()
    if args.as_json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
        return 0
    print(
        f"{'Benchmark':<26} {'N':>6} {'k':>3} {'b':>4} {'lam*':>4} {'Dirty':>5} "
        f"{'TotToff':>9} {'TotQ':>5} {'T*Q*':>12} {'vs l=1':>7}"
    )
    print("-" * 91)
    for r in rows:
        print(
            f"{r.label:<26} {r.n_entries:>6} {r.chunk_k:>3} {r.out_bits:>4} {r.lam:>4} "
            f"{r.dirty_borrowed:>5} {r.total_toff:>9} {r.total_qubits:>5} "
            f"{r.tq_product:>12} {r.speedup_vs_lam1:>6.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
