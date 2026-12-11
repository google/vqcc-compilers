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

"""Clean-room Double-Factorized + Symmetry-Shift (dfthcsos) compiler for Kaggle VQCC.

Targets Benchmark III (`dfthcsos`), which minimizes:
    Cost = lambda_eff * T * Q,    lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))
subject to:
    - Contiguous `dfthcsos/angle_k_0 .. angle_k_{n-1}.kmx` (each STRICTLY <= 128 qubits)
    - `dfthcsos/submission.npz` containing required keys:
      `U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`, `tree_edges`
    - Published full-scale floors (locked against official evaluator once downloaded):
      `E_gap > 3.914898 Ha`, `Lambda > 49.0 Ha`.

Key optimizations (100% open-source stdlib + NumPy + SciPy + Cirq):
  1. Fixed-particle-number jointly convex BLISS symmetry shift (`L' = L - c_t * I`):
     coordinate minimization of `lambda_1(c) + lambda_2(c)` strictly guarantees
     `lambda_shifted <= lambda_raw` with ZERO sector energy error and ZERO gates,
     with pre-factorized leaf support (`factorize_from_leaves`) avoiding `O(M^4)` memory.
  2. Reverse Cuthill-McKee orbital reordering (strictly preserving `SO(M)`) +
     Givens small-angle pruning + quantized `U_eff` synchronization so exported
     `submission.npz` unitaries match compiled `angle_k_<i>.kmx` circuits.
  3. Zero-subtree-skipping Babbush unary-iteration `angle_k_<i>.kmx` QROM compiler
     with cost-optimal general multi-angle packing (`optimal_k_pack`, minimizing
     `Q * T` on pruned/trimmed words) strictly within the `<= 128` logical qubit cap.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain
import math
from operator import itemgetter
from pathlib import Path
from typing import Sequence

import cirq
import numpy as np
from scipy.linalg import blas as _scipy_blas
from scipy.optimize import linear_sum_assignment, minimize_scalar

import invsqrt_compiler as isc
import kickmix_bridge as kmx
import select_swap_qrom as ssq

DFTHCSOS_EGAP_FLOOR_HA = 3.914898
DFTHCSOS_LAMBDA_FLOOR_HA = 49.0
MAX_ANGLE_QUBITS = kmx.DFTHCSOS_MAX_ANGLE_QUBITS


@dataclass(frozen=True)
class DFFactorization:
    """Truncated double-factorized Hamiltonian with optional L1 symmetry shifts."""

    n_orbitals: int
    n_elec: int
    n_leaves: int
    leaf_signs: np.ndarray          # (L,) float64 in {-1, +1}
    u_mats: np.ndarray              # (L, M, M) orthonormal matrices in SO(M)
    w_eigs: np.ndarray              # (L, M) shifted leaf eigenvalues
    c_shifts: np.ndarray            # (L,) per-leaf scalar symmetry shifts
    h1_shifted: np.ndarray          # (M, M) shifted effective one-body matrix
    const_shift: float              # absorbed fixed-n_elec scalar energy offset
    lambda_1_raw: float
    lambda_2_raw: float
    lambda_1_shifted: float
    lambda_2_shifted: float
    frob_err_two_body: float
    max_err_two_body: float

    @property
    def lambda_raw(self) -> float:
        return self.lambda_1_raw + self.lambda_2_raw

    @property
    def lambda_shifted(self) -> float:
        return self.lambda_1_shifted + self.lambda_2_shifted


@dataclass(frozen=True)
class CompiledAngleOracle:
    """Gate-level reversible QROM circuit for one `angle_k_<i>.kmx` file."""

    leaf_index: int
    n_angles: int
    angle_bits: int
    k_pack: int
    n_words: int
    addr_bits: int
    packed_words: tuple[int, ...]
    circuit: cirq.Circuit
    registers: dict[str, list[cirq.LineQubit]]
    kmx_text: str
    stats: kmx.KmxStats


def _ensure_so(u: np.ndarray) -> np.ndarray:
    """Ensure det(U) == +1 by negating column 0 if needed (leaves U diag(w) U^T unchanged)."""
    out = np.array(u, dtype=np.float64, copy=True)
    if np.linalg.det(out) < 0.0:
        out[:, 0] *= -1.0
    return out


def _one_body_lambda_shifted(h1_mat: np.ndarray) -> tuple[float, float]:
    """Return (min_lambda_1, optimal_c1) where c1 = median(eigvals(h1_mat))."""
    e = np.linalg.eigvalsh(0.5 * (h1_mat + h1_mat.T))
    c1 = float(np.median(e))
    return 0.5 * float(np.sum(np.abs(e - c1))), c1


def _run_convex_symmetry_shift(
    h1_sym: np.ndarray,
    leaf_signs: np.ndarray,
    u_mats: np.ndarray,
    w_raw: np.ndarray,
    l_mats: np.ndarray,
    n_elec: int,
    apply_shift: bool,
    shift_passes: int,
    xatol: float,
    frob_err: float,
    max_err: float,
) -> DFFactorization:
    n_leaves, m = w_raw.shape
    lambda_1_raw = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(h1_sym))))
    lambda_2_raw = float(0.25 * np.sum(np.sum(np.abs(w_raw), axis=1) ** 2))

    c_shifts = np.zeros(n_leaves, dtype=np.float64)
    h1_accum = h1_sym.copy()
    if apply_shift and n_elec >= 0:
        for pass_i in range(max(1, shift_passes)):
            max_delta = 0.0
            pass_tol = max(xatol, 1e-3) if (pass_i == 0 and shift_passes > 1) else xatol
            for t_idx in range(n_leaves):
                w = w_raw[t_idx]
                sgn = float(leaf_signs[t_idx])
                lt = l_mats[t_idx]
                c_prev = float(c_shifts[t_idx])
                h1_rest = h1_accum - sgn * c_prev * float(n_elec) * lt

                def _obj(c_val: float) -> float:
                    l2 = 0.25 * (float(np.sum(np.abs(w - c_val))) ** 2)
                    l1, _ = _one_body_lambda_shifted(h1_rest + sgn * c_val * float(n_elec) * lt)
                    return l1 + l2

                lo_b, hi_b = float(w.min()), float(w.max())
                best_c = c_prev
                best_v = _obj(c_prev)
                if hi_b > lo_b:
                    res = minimize_scalar(
                        _obj,
                        bounds=(lo_b, hi_b),
                        method="bounded",
                        options={"xatol": pass_tol},
                    )
                    for cand in (0.0, float(np.median(w)), float(res.x)):
                        v = _obj(cand)
                        if v < best_v:
                            best_v = v
                            best_c = cand
                max_delta = max(max_delta, abs(best_c - c_prev))
                c_shifts[t_idx] = best_c
                h1_accum = h1_rest + sgn * best_c * float(n_elec) * lt
            if max_delta < 1e-6:
                break

    w_eigs = w_raw - c_shifts[:, None]
    lambda_2_shifted = float(0.25 * np.sum(np.sum(np.abs(w_eigs), axis=1) ** 2))
    const_shift = float(-0.5 * np.sum(leaf_signs * (c_shifts * float(n_elec)) ** 2))

    if apply_shift:
        lambda_1_shifted, c1 = _one_body_lambda_shifted(h1_accum)
        h1_eff = 0.5 * (h1_accum + h1_accum.T) - c1 * np.eye(m, dtype=np.float64)
        const_shift += c1 * float(n_elec)
    else:
        h1_eff = 0.5 * (h1_accum + h1_accum.T)
        lambda_1_shifted = lambda_1_raw

    return DFFactorization(
        n_orbitals=m,
        n_elec=n_elec,
        n_leaves=n_leaves,
        leaf_signs=leaf_signs,
        u_mats=u_mats,
        w_eigs=w_eigs,
        c_shifts=c_shifts,
        h1_shifted=h1_eff,
        const_shift=const_shift,
        lambda_1_raw=lambda_1_raw,
        lambda_2_raw=lambda_2_raw,
        lambda_1_shifted=lambda_1_shifted,
        lambda_2_shifted=lambda_2_shifted,
        frob_err_two_body=frob_err,
        max_err_two_body=max_err,
    )


def factorize_from_leaves(
    h1: np.ndarray,
    leaf_signs: Sequence[float] | np.ndarray,
    l_mats: Sequence[np.ndarray] | np.ndarray,
    n_elec: int,
    eig_tol: float = 0.0,
    apply_shift: bool = True,
    shift_passes: int = 2,
    xatol: float = 1e-4,
) -> DFFactorization:
    """Factorize pre-decomposed symmetric two-body leaves `(sgn_t, L_t)` without `O(M^4)` RAM."""
    h1_sym = np.asarray(h1, dtype=np.float64)
    m = h1_sym.shape[0]
    h1_sym = 0.5 * (h1_sym + h1_sym.T)
    signs = np.asarray(leaf_signs, dtype=np.float64)
    mats = np.asarray(l_mats, dtype=np.float64)
    n_leaves = len(signs)
    if h1_sym.shape != (m, m) or mats.shape != (n_leaves, m, m):
        raise ValueError(f"Shape mismatch: h1={h1_sym.shape}, l_mats={mats.shape}, signs={signs.shape}")

    u_mats = np.zeros((n_leaves, m, m), dtype=np.float64)
    w_raw = np.zeros((n_leaves, m), dtype=np.float64)
    l_trunc = np.zeros((n_leaves, m, m), dtype=np.float64)
    for t_idx in range(n_leaves):
        lt = 0.5 * (mats[t_idx] + mats[t_idx].T)
        w, u = np.linalg.eigh(lt)
        if eig_tol > 0.0:
            w = np.where(np.abs(w) >= eig_tol, w, 0.0)
        u = _ensure_so(u)
        u_mats[t_idx] = u
        w_raw[t_idx] = w
        l_trunc[t_idx] = (u * w) @ u.T

    return _run_convex_symmetry_shift(
        h1_sym=h1_sym,
        leaf_signs=signs,
        u_mats=u_mats,
        w_raw=w_raw,
        l_mats=l_trunc,
        n_elec=n_elec,
        apply_shift=apply_shift,
        shift_passes=shift_passes,
        xatol=xatol,
        frob_err=0.0,
        max_err=0.0,
    )


def double_factorize_with_shift(
    h1: np.ndarray,
    eri: np.ndarray,
    n_elec: int,
    max_leaves: int | None = None,
    leaf_tol: float = 1e-8,
    eig_tol: float = 0.0,
    apply_shift: bool = True,
    shift_passes: int = 2,
    xatol: float = 1e-4,
) -> DFFactorization:
    """Compute double factorization of chemists' two-electron tensor `eri[p,q,r,s]`.

    In a fixed-electron-number sector `sum_p E_{pp} = n_elec`, shifting each leaf
    `L_t -> L_t - c_t I` leaves all sector matrix elements invariant:
        0.5 * L_t^2 = 0.5 * (L_t - c_t I)^2 + c_t * n_elec * L_t - 0.5 * c_t^2 * n_elec^2.
    Coordinate minimization of `lambda_1(c) + lambda_2(c)` strictly guarantees
    `lambda_shifted <= lambda_raw`.
    """
    h1 = np.asarray(h1, dtype=np.float64)
    eri = np.asarray(eri, dtype=np.float64)
    m = h1.shape[0]
    if h1.shape != (m, m) or eri.shape != (m, m, m, m):
        raise ValueError(f"Shape mismatch: h1={h1.shape}, eri={eri.shape}")

    v_mat = 0.5 * (eri.reshape(m * m, m * m) + eri.reshape(m * m, m * m).T)
    evals, evecs = np.linalg.eigh(v_mat)
    order = np.argsort(np.abs(evals))[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    keep = [i for i, val in enumerate(evals) if abs(val) > leaf_tol]
    if max_leaves is not None:
        keep = keep[:max_leaves]
    if not keep:
        keep = [0]

    n_leaves = len(keep)
    leaf_signs = np.zeros(n_leaves, dtype=np.float64)
    u_mats = np.zeros((n_leaves, m, m), dtype=np.float64)
    w_raw = np.zeros((n_leaves, m), dtype=np.float64)
    l_mats = np.zeros((n_leaves, m, m), dtype=np.float64)

    v_recon = np.zeros((m, m, m, m), dtype=np.float64)
    for t_idx, src_i in enumerate(keep):
        lam = float(evals[src_i])
        sgn = 1.0 if lam >= 0.0 else -1.0
        leaf_signs[t_idx] = sgn
        lt = 0.5 * math.sqrt(abs(lam)) * (
            evecs[:, src_i].reshape(m, m) + evecs[:, src_i].reshape(m, m).T
        )
        w, u = np.linalg.eigh(lt)
        if eig_tol > 0.0:
            w = np.where(np.abs(w) >= eig_tol, w, 0.0)
        u = _ensure_so(u)
        lt_trunc = (u * w) @ u.T
        v_recon += sgn * np.einsum("pq,rs->pqrs", lt_trunc, lt_trunc)
        u_mats[t_idx] = u
        w_raw[t_idx] = w
        l_mats[t_idx] = lt_trunc

    h1_sym = 0.5 * (h1 + h1.T)
    diff = eri - v_recon
    return _run_convex_symmetry_shift(
        h1_sym=h1_sym,
        leaf_signs=leaf_signs,
        u_mats=u_mats,
        w_raw=w_raw,
        l_mats=l_mats,
        n_elec=n_elec,
        apply_shift=apply_shift,
        shift_passes=shift_passes,
        xatol=xatol,
        frob_err=float(np.linalg.norm(diff)),
        max_err=float(np.max(np.abs(diff))),
    )


def quantize_angles(angles_rad: np.ndarray, angle_bits: int) -> list[int]:
    """Quantize angles in radians to unsigned `angle_bits`-bit modular integers."""
    if angle_bits < 2 or angle_bits > 30:
        raise ValueError(f"angle_bits must be in [2, 30], got {angle_bits}")
    mod = 1 << angle_bits
    scale = mod / (2.0 * math.pi)
    return [int(round(float(th) * scale)) % mod for th in angles_rad]


def _pack_word_list(q_ints: Sequence[int], angle_bits: int, k_pack: int) -> tuple[list[int], int, int]:
    n_angles = len(q_ints)
    n_words = math.ceil(n_angles / k_pack)
    addr_bits = (n_words - 1).bit_length() if n_words > 1 else 0
    padded_len = 1 << addr_bits
    packed: list[int] = []
    for wi in range(padded_len):
        word = 0
        for slot in range(k_pack):
            ai = wi * k_pack + slot
            if ai < n_angles:
                word |= q_ints[ai] << (slot * angle_bits)
        packed.append(word)
    return packed, n_words, addr_bits


def _sparse_qrom_ccx(values: Sequence[int], lo_bits: int) -> int:
    """Exact CCX count emitted by `_emit_unary_qrom` for `lo_bits` address qubits."""
    if lo_bits == 0:
        return 0
    n_full = 1 << lo_bits
    n_in = len(values)
    vals = list(values[:n_full]) if n_in >= n_full else list(values) + [0] * (n_full - n_in)
    ccx = 0
    lvl: list[bool] = []
    append = lvl.append
    for i in range(0, n_full, 2):
        a = vals[i]
        b = vals[i + 1]
        if a != b:
            ccx += 2
            append(True)
        else:
            append(a != 0)
    while len(lvl) > 1:
        lvl = [a or b for a, b in zip(lvl[0::2], lvl[1::2])]
        ccx += 2 * lvl.count(True)
    return ccx


def _oracle_ccx_from_packed(packed: Sequence[int], addr_bits: int) -> int:
    if addr_bits == 0:
        return 0
    half = 1 << (addr_bits - 1)
    return _sparse_qrom_ccx(packed[:half], addr_bits - 1) + _sparse_qrom_ccx(
        packed[half:], addr_bits - 1
    )


_ADAPTIVE_QROM_EXACT_MAX_BITS = 9
_GF2_CNOT_MAX_BITS = 10

_SPLIT_BIT_GETTERS: dict[int, dict[int, tuple[itemgetter, itemgetter]]] = {}
for _k in range(3, _GF2_CNOT_MAX_BITS + 1):
    _sp = 1 << _k
    _SPLIT_BIT_GETTERS[_k] = {}
    for _b in range(1, _k - 1):
        _ch = 1 << _b
        _st = _ch << 1
        _lo_idx = [x for s in range(0, _sp, _st) for x in range(s, s + _ch)]
        _hi_idx = [x for s in range(0, _sp, _st) for x in range(s + _ch, s + _st)]
        _SPLIT_BIT_GETTERS[_k][_b] = (itemgetter(*_lo_idx), itemgetter(*_hi_idx))


def _split_subcube_bit(
    vals: tuple[int, ...], span: int, bit: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split a power-of-two truth-table tuple `vals` along local address `bit`."""
    half = span >> 1
    chunk = 1 << bit
    if chunk == half:
        return vals[:chunk], vals[chunk:]
    if chunk == 1:
        return vals[0::2], vals[1::2]
    k = span.bit_length() - 1
    getters = _SPLIT_BIT_GETTERS.get(k)
    if getters is not None:
        glo, ghi = getters[bit]
        return glo(vals), ghi(vals)
    step = chunk << 1
    return (
        tuple(chain.from_iterable(vals[s : s + chunk] for s in range(0, span, step))),
        tuple(chain.from_iterable(vals[s + chunk : s + step] for s in range(0, span, step))),
    )


def _common_xor_word(vals: Sequence[int]) -> int:
    """Bitwise AND across all words in `vals` (bits shared by every address)."""
    common = vals[0]
    for v in vals[1:]:
        common &= v
        if common == 0:
            return 0
    return common


def _gf2_match_dir_basis(vals: tuple[int, ...], addr_bits: int) -> list[int]:
    """Build a full-rank `GF(2)` address direction basis favoring repeated word XOR collisions."""
    n = 1 << addr_bits
    by_val: dict[int, list[int]] = {}
    for x, val in enumerate(vals):
        by_val.setdefault(val, []).append(x)
    matches = [0] * n
    for xs in by_val.values():
        lx = len(xs)
        if lx >= 2:
            for i in range(lx):
                xi = xs[i]
                for j in range(i + 1, lx):
                    matches[xi ^ xs[j]] += 2

    ranked_dirs = sorted(range(1, n), key=lambda v: (-matches[v], v.bit_count(), v))
    dir_basis: list[int] = []
    pivots: list[tuple[int, int]] = []
    for v in ranked_dirs:
        w = v
        for piv, b in pivots:
            if w & piv:
                w ^= b
        if w:
            piv = 1 << (w.bit_length() - 1)
            pivots.append((piv, w))
            dir_basis.append(v)
            if len(dir_basis) == addr_bits:
                break
    return dir_basis


def _gf2_decompose_matrix_to_cnots(rows: list[int], addr_bits: int) -> list[tuple[int, int]]:
    """Decompose an invertible `a x a` `GF(2)` row-matrix into forward `(ctrl, tgt)` CNOTs."""
    a_rows = list(rows)
    ops_rev: list[tuple[int, int]] = []
    for col in range(addr_bits):
        piv = -1
        for r in range(col, addr_bits):
            if (a_rows[r] >> col) & 1:
                piv = r
                break
        if piv == -1:
            raise ValueError("Singular GF(2) address transformation matrix")
        if piv != col:
            a_rows[col], a_rows[piv] = a_rows[piv], a_rows[col]
            ops_rev.extend(((col, piv), (piv, col), (col, piv)))
        for r in range(addr_bits):
            if r != col and ((a_rows[r] >> col) & 1):
                a_rows[r] ^= a_rows[col]
                ops_rev.append((col, r))
    return list(reversed(ops_rev))


def _gf2_dir_basis_to_cnot_gates(dir_basis: Sequence[int], addr_bits: int) -> list[tuple[int, int]]:
    """Synthesize `(ctrl, tgt)` CNOT gates mapping `|x> -> |y>` where `x = XOR_i y_i * dir_basis[i]`."""
    m_rows = [0] * addr_bits
    inv_rows = [1 << r for r in range(addr_bits)]
    for col, vec in enumerate(dir_basis):
        for r in range(addr_bits):
            if (vec >> r) & 1:
                m_rows[r] |= 1 << col

    for col in range(addr_bits):
        piv = -1
        for r in range(col, addr_bits):
            if (m_rows[r] >> col) & 1:
                piv = r
                break
        if piv == -1:
            raise ValueError("dir_basis is not full rank over GF(2)")
        if piv != col:
            m_rows[col], m_rows[piv] = m_rows[piv], m_rows[col]
            inv_rows[col], inv_rows[piv] = inv_rows[piv], inv_rows[col]
        for r in range(addr_bits):
            if r != col and ((m_rows[r] >> col) & 1):
                m_rows[r] ^= m_rows[col]
                inv_rows[r] ^= inv_rows[col]
    return _gf2_decompose_matrix_to_cnots(inv_rows, addr_bits)


def _gf2_simplify_cnot_steps(
    init_dir_basis: Sequence[int] | None,
    cnot_steps: Sequence[tuple[int, int]],
    addr_bits: int,
) -> tuple[tuple[tuple[int, int], ...], list[int]]:
    """Collapse an initial basis map plus extra CNOT steps into a minimal CNOT sequence + `y -> x` LUT."""
    gates = (
        list(_gf2_dir_basis_to_cnot_gates(init_dir_basis, addr_bits))
        if init_dir_basis is not None
        else []
    )
    gates.extend(cnot_steps)
    if not gates:
        return (), list(range(1 << addr_bits))

    rows = [1 << r for r in range(addr_bits)]
    for ctrl, tgt in gates:
        rows[tgt] ^= rows[ctrl]
    clean_fwd = tuple(_gf2_decompose_matrix_to_cnots(rows, addr_bits))
    n = 1 << addr_bits
    map_x = [0] * n
    for x in range(n):
        y = x
        for ctrl, tgt in clean_fwd:
            if (y >> ctrl) & 1:
                y ^= 1 << tgt
        map_x[y] = x
    return clean_fwd, map_x


def _gf2_remap_table_from_dir_basis(
    vals: tuple[int, ...], addr_bits: int, dir_basis: Sequence[int]
) -> tuple[int, ...]:
    """Permute `vals` in `O(2^a)` into transformed coordinates `x = XOR_i y_i * dir_basis[i]`."""
    n = 1 << addr_bits
    map_x = [0] * n
    for i, vec in enumerate(dir_basis):
        step = 1 << i
        for prefix in range(step):
            map_x[step | prefix] = map_x[prefix] ^ vec
    return tuple(vals[map_x[y]] for y in range(n))


def _gf2_apply_cnots(
    vals: tuple[int, ...], addr_bits: int, fwd_cnots: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    """Permute `vals` under an in-place forward `GF(2)` CNOT sequence on `addr_bits`."""
    if not fwd_cnots:
        return vals
    n = 1 << addr_bits
    map_x = [0] * n
    for x in range(n):
        y = x
        for ctrl_b, tgt_b in fwd_cnots:
            if (y >> ctrl_b) & 1:
                y ^= 1 << tgt_b
        map_x[y] = x
    return tuple(vals[map_x[y]] for y in range(n))


_PARITY_MATS: dict[int, np.ndarray] = {}
for _pk in range(2, _ADAPTIVE_QROM_EXACT_MAX_BITS + 1):
    _pn = 1 << _pk
    _xs = np.arange(_pn, dtype=np.uint16)[:, None]
    _vs = np.arange(1, _pn, dtype=np.uint16)[None, :]
    _and_mat = _xs & _vs
    _bc = np.zeros_like(_and_mat, dtype=np.uint8)
    for _pb in range(_pk):
        _bc ^= ((_and_mat >> _pb) & 1).astype(np.uint8)
    _PARITY_MATS[_pk] = _bc.T

_PARITY_PAIRS_MASK: dict[int, list[tuple[int, int, tuple[tuple[int, int], ...]]]] = {}
for _pk in range(2, 5):
    _entries: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
    for _pv in range(1, 1 << _pk):
        if (_pv & (_pv - 1)) == 0:
            continue
        _ppiv = (_pv & -_pv).bit_length() - 1
        _pcnots = tuple((j, _ppiv) for j in range(_pk) if j != _ppiv and ((_pv >> j) & 1))
        _entries.append((_pv, _ppiv, _pcnots))
    _PARITY_PAIRS_MASK[_pk] = _entries

_COORD_DP_MEMO: dict[tuple[tuple[int, ...], bool], tuple[int, tuple[str, int] | None]] = {}


def _parity_split_and_cnots(
    vals: tuple[int, ...], k: int, v: int, piv: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Split `k`-bit truth table `vals` along parity `<v, x>` pivoting on `piv`."""
    if v == (1 << piv):
        lo, hi = _split_subcube_bit(vals, 1 << k, piv)
        return lo, hi, ()
    n = 1 << k
    low_mask = (1 << piv) - 1
    v_other = v ^ (1 << piv)
    piv_bit = 1 << piv
    cnots = tuple((j, piv) for j in range(k) if j != piv and ((v >> j) & 1))
    lo = [0] * (n >> 1)
    hi = [0] * (n >> 1)
    for y_other in range(n >> 1):
        base_x = (y_other & low_mask) | ((y_other & ~low_mask) << 1)
        if (base_x & v_other).bit_count() & 1:
            lo[y_other] = vals[base_x | piv_bit]
            hi[y_other] = vals[base_x]
        else:
            lo[y_other] = vals[base_x]
            hi[y_other] = vals[base_x | piv_bit]
    return tuple(lo), tuple(hi), cnots


def _top_parity_cands(
    t: tuple[int, ...], k: int, top_n: int = 8
) -> list[tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...], int, int]]:
    """Rank weight >= 2 parity functionals `<v, x>` on `t` by split unique-word cost."""
    if k < 2 or k > _ADAPTIVE_QROM_EXACT_MAX_BITS:
        return []
    n = 1 << k
    if k <= 4:
        cands = []
        for v, piv, cnots in _PARITY_PAIRS_MASK[k]:
            lo, hi, _ = _parity_split_and_cnots(t, k, v, piv)
            u0, u1 = len(set(lo)), len(set(hi))
            if lo == hi:
                return [(v, piv, lo, hi, cnots, u0, u1)]
            sc = (max(0, u0 - 1) + max(0, u1 - 1)) * 4 + min(u0, u1)
            cands.append((sc, v, piv, lo, hi, cnots, u0, u1))
        cands.sort(key=lambda it: (it[0], it[1]))
        return [(v, piv, lo, hi, cnots, u0, u1) for _, v, piv, lo, hi, cnots, u0, u1 in cands[:top_n]]

    val_to_id: dict[int, int] = {}
    ids = np.empty(n, dtype=np.int16)
    for idx, val in enumerate(t):
        cid = val_to_id.get(val)
        if cid is None:
            cid = len(val_to_id)
            val_to_id[val] = cid
        ids[idx] = cid
    u = len(val_to_id)
    pm = _PARITY_MATS[k]
    oh = np.zeros((n, u), dtype=np.uint16)
    oh[np.arange(n), ids] = 1
    cnt1 = pm @ oh
    tot = oh.sum(axis=0)
    cnt0 = tot[None, :] - cnt1
    u0 = np.count_nonzero(cnt0, axis=1)
    u1 = np.count_nonzero(cnt1, axis=1)
    score = (np.maximum(0, u0 - 1) + np.maximum(0, u1 - 1)) * 4 + np.minimum(u0, u1)
    order = np.argsort(score, kind="stable")
    out = []
    for r in order:
        v = int(r) + 1
        if (v & (v - 1)) == 0:
            continue
        piv = (v & -v).bit_length() - 1
        lo, hi, cnots = _parity_split_and_cnots(t, k, v, piv)
        out.append((v, piv, lo, hi, cnots, int(u0[r]), int(u1[r])))
        if len(out) >= top_n:
            break
    return out


def _solve_adaptive_qrom_dp(
    root_t: tuple[int, ...],
    addr_bits: int,
    *,
    exact_max_bits: int = _ADAPTIVE_QROM_EXACT_MAX_BITS,
    is_top: bool = True,
) -> tuple[int, dict[tuple[tuple[int, ...], bool], tuple[str, int]]]:
    """Compute minimal-CCX adaptive binary-tree unary QROM plan for fixed coordinates `root_t`."""
    if addr_bits == 0:
        return 0, {}
    use_pers = exact_max_bits == _ADAPTIVE_QROM_EXACT_MAX_BITS
    memo: dict[tuple[tuple[int, ...], bool], int] = {}
    choices: dict[tuple[tuple[int, ...], bool], tuple[str, int]] = {}

    def _put_pers(key: tuple[tuple[int, ...], bool], cost_v: int, act_v: tuple[str, int] | None) -> None:
        if len(_COORD_DP_MEMO) > 200000:
            _COORD_DP_MEMO.clear()
        _COORD_DP_MEMO[key] = (cost_v, act_v)

    def solve(t: tuple[int, ...], k: int, top_flag: bool) -> int:
        n = 1 << k
        if t.count(t[0]) == n:
            return 0
        common = _common_xor_word(t)
        if common:
            t = tuple(x ^ common for x in t)
        if k == 1:
            return 0 if top_flag else 2
        key = (t, top_flag)
        if use_pers and k <= 7:
            pers = _COORD_DP_MEMO.get(key)
            if pers is not None:
                c_val, act = pers
                if act is not None:
                    choices[key] = act
                return c_val
        if key in memo:
            return memo[key]
        u = len(set(t))
        if u == n:
            res = 4 * ((1 << (k - 1)) - 1) if top_flag else 2 * (n - 1)
            memo[key] = res
            return res

        halves: list[tuple[int, tuple[int, ...], tuple[int, ...], int, int]] = []
        for b in range(k - 1, -1, -1):
            lo, hi = _split_subcube_bit(t, n, b)
            if lo == hi:
                c_sub = solve(lo, k - 1, top_flag)
                memo[key] = c_sub
                act = ("skip", b)
                choices[key] = act
                if use_pers and k <= 7:
                    _put_pers(key, c_sub, act)
                return c_sub
            halves.append((b, lo, hi, len(set(lo)), len(set(hi))))

        cost_here = 0 if top_flag else 2
        if k > exact_max_bits:
            b, lo, hi, _, _ = min(
                halves, key=lambda item: (-(item[3] == 1 or item[4] == 1), item[3] + item[4], -item[0])
            )
            res = cost_here + solve(lo, k - 1, False) + solve(hi, k - 1, False)
            memo[key] = res
            choices[key] = ("split", b)
            return res

        halves.sort(key=lambda item: (item[3] + item[4], -item[0]))
        best = 10**18
        best_b = k - 1
        target_lb = 2 * max(0, u - (2 if top_flag else 1))
        for b, lo, hi, u0, u1 in halves:
            lb0 = 2 * max(0, u0 - 1)
            lb1 = 2 * max(0, u1 - 1)
            if cost_here + lb0 + lb1 >= best:
                continue
            if lb0 <= lb1:
                c0 = solve(lo, k - 1, False)
                if cost_here + c0 + lb1 >= best:
                    continue
                c1 = solve(hi, k - 1, False)
            else:
                c1 = solve(hi, k - 1, False)
                if cost_here + c1 + lb0 >= best:
                    continue
                c0 = solve(lo, k - 1, False)
            tot = cost_here + c0 + c1
            if tot < best:
                best = tot
                best_b = b
                if best == target_lb:
                    break
        memo[key] = best
        act = ("split", best_b)
        choices[key] = act
        if use_pers and k <= 7:
            _put_pers(key, best, act)
        return best

    best_cost = solve(root_t, addr_bits, is_top)
    if use_pers:
        def fill_ch(tt: tuple[int, ...], kk: int, tf: bool) -> None:
            nn = 1 << kk
            if tt.count(tt[0]) == nn:
                return
            cm = _common_xor_word(tt)
            if cm:
                tt = tuple(x ^ cm for x in tt)
            if kk <= 1 or len(set(tt)) == nn:
                return
            ky = (tt, tf)
            if ky not in choices:
                pers = _COORD_DP_MEMO.get(ky)
                if pers is not None and pers[1] is not None:
                    choices[ky] = pers[1]
            act = choices.get(ky)
            if act is None:
                return
            kind, b = act
            lo, hi = _split_subcube_bit(tt, nn, b)
            if kind == "skip":
                fill_ch(lo, kk - 1, tf)
            else:
                if any(lo):
                    fill_ch(lo, kk - 1, False)
                if any(hi):
                    fill_ch(hi, kk - 1, False)

        fill_ch(root_t, addr_bits, is_top)
    if addr_bits > exact_max_bits and is_top:
        lin_cost = _oracle_ccx_from_packed(root_t, addr_bits)
        if best_cost >= lin_cost:
            return lin_cost, {}
    return best_cost, choices


def _adaptive_qrom_plan(
    packed: Sequence[int],
    addr_bits: int,
    *,
    exact_max_bits: int = _ADAPTIVE_QROM_EXACT_MAX_BITS,
) -> tuple[int, dict[tuple[tuple[int, ...], bool], tuple[str, int]]]:
    """Compute minimal-CCX adaptive binary-tree unary QROM plan with zero extra qubits.

    Uses exact memoized DP with distinct-value lower-bound pruning up to `exact_max_bits`,
    skipping `L == R` don't-care bits for 0 CCX and keeping `anc_reg` width `max(0, addr_bits - 1)`.
    """
    if addr_bits == 0:
        return 0, {}
    n_full = 1 << addr_bits
    root_t = tuple(packed[:n_full]) + (0,) * max(0, n_full - len(packed))
    return _solve_adaptive_qrom_dp(root_t, addr_bits, exact_max_bits=exact_max_bits)


@lru_cache(maxsize=4096)
def _adaptive_qrom_best_basis(
    root_t: tuple[int, ...], addr_bits: int
) -> tuple[int, tuple[tuple[int, int], ...]]:
    """Optimize `GF(2)` CNOT address basis + adaptive tree plan (`0 CCX`, `0` ancilla overhead)."""
    if addr_bits == 0:
        return 0, ()
    best_cost, _ = _solve_adaptive_qrom_dp(
        root_t, addr_bits, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS
    )
    if addr_bits < 2 or addr_bits > _GF2_CNOT_MAX_BITS or len(set(root_t)) <= 2:
        return best_cost, ()

    init_dir_basis: list[int] | None = None
    best_t = root_t
    match_basis = _gf2_match_dir_basis(root_t, addr_bits)
    t_match = _gf2_remap_table_from_dir_basis(root_t, addr_bits, match_basis)
    cost_match, _ = _solve_adaptive_qrom_dp(
        t_match, addr_bits, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS
    )
    if cost_match < best_cost:
        best_cost = cost_match
        best_t = t_match
        init_dir_basis = match_basis

    # Surrogate-guided single-CNOT hill-climb (exact_max_bits=3) with top-3 exact verification.
    n = 1 << addr_bits
    cnot_steps: list[tuple[int, int]] = []
    cur_t = best_t
    for _ in range(2):
        cands: list[tuple[int, int, int, tuple[int, ...]]] = []
        for tgt in range(addr_bits):
            mt = 1 << tgt
            for ctrl in range(addr_bits):
                if tgt == ctrl:
                    continue
                mc = 1 << ctrl
                nxt = tuple(cur_t[x ^ mt] if (x & mc) else cur_t[x] for x in range(n))
                sc, _ = _solve_adaptive_qrom_dp(nxt, addr_bits, exact_max_bits=3)
                cands.append((sc, ctrl, tgt, nxt))
        cands.sort(key=lambda item: (item[0], item[1], item[2]))
        improved = False
        for _, ctrl, tgt, nxt in cands[:3]:
            ec, _ = _solve_adaptive_qrom_dp(
                nxt, addr_bits, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS
            )
            if ec < best_cost:
                best_cost = ec
                cur_t = nxt
                cnot_steps.append((ctrl, tgt))
                improved = True
                break
        if not improved:
            break

    if init_dir_basis is None and not cnot_steps:
        return best_cost, ()
    clean_fwd, _ = _gf2_simplify_cnot_steps(init_dir_basis, cnot_steps, addr_bits)
    return best_cost, clean_fwd


@lru_cache(maxsize=4096)
def _adaptive_qrom_best_plan(root_t: tuple[int, ...], addr_bits: int) -> tuple[int, dict]:
    """Optimize hierarchical subtree parity-split + subtree `GF(2)` CNOT QROM (`0 CCX`, `0` ancilla overhead)."""
    if addr_bits == 0:
        return 0, {"mode": "const"}

    base_cost, base_fwd = _adaptive_qrom_best_basis(root_t, addr_bits)
    mapped_root = _gf2_apply_cnots(root_t, addr_bits, base_fwd)
    if addr_bits > _GF2_CNOT_MAX_BITS or len(set(mapped_root)) <= 2:
        dp_cost, ch = _solve_adaptive_qrom_dp(
            mapped_root, addr_bits, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=True
        )
        if not ch and addr_bits > _ADAPTIVE_QROM_EXACT_MAX_BITS and mapped_root.count(mapped_root[0]) != (1 << addr_bits):
            return dp_cost, {"mode": "linear", "base_fwd": base_fwd, "mapped_root": mapped_root}
        return dp_cost, {"mode": "dp", "base_fwd": base_fwd, "mapped_root": mapped_root, "choices": ch}

    node_cache: dict[tuple[tuple[int, ...], bool], int] = {}
    node_actions: dict[tuple[tuple[int, ...], bool], tuple] = {}

    def opt(cur_t: tuple[int, ...], k: int, is_top: bool) -> int:
        n = 1 << k
        if cur_t.count(cur_t[0]) == n:
            return 0
        cm = _common_xor_word(cur_t)
        if cm:
            cur_t = tuple(x ^ cm for x in cur_t)
        if k == 1:
            return 0 if is_top else 2
        key = (cur_t, is_top)
        if key in node_cache:
            return node_cache[key]

        u = len(set(cur_t))
        lb = 2 * max(0, u - (2 if is_top else 1))
        _, ch = _solve_adaptive_qrom_dp(
            cur_t, k, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=is_top
        )
        kind, b = ch.get((cur_t, is_top), ("split", k - 1))
        lo, hi = _split_subcube_bit(cur_t, n, b)
        if kind == "skip":
            res = opt(lo, k - 1, is_top)
            node_cache[key] = res
            node_actions[key] = ("coord", "skip", b)
            return res

        cost_here = 0 if is_top else 2
        best = cost_here + (opt(lo, k - 1, False) if any(lo) else 0) + (opt(hi, k - 1, False) if any(hi) else 0)
        best_action: tuple = ("coord", "split", b)
        if best == lb or k < 3:
            node_cache[key] = best
            node_actions[key] = best_action
            return best

        if 3 <= k <= _ADAPTIVE_QROM_EXACT_MAX_BITS:
            for _, piv, plo, phi, pcnots, u0, u1 in _top_parity_cands(cur_t, k, top_n=8):
                if plo == phi:
                    res = opt(plo, k - 1, is_top)
                    node_cache[key] = res
                    node_actions[key] = ("parity_skip", piv, pcnots, plo)
                    return res
                lb0, lb1 = 2 * max(0, u0 - 1), 2 * max(0, u1 - 1)
                if cost_here + lb0 + lb1 >= best:
                    continue
                pl0 = (
                    _solve_adaptive_qrom_dp(
                        plo, k - 1, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=False
                    )[0]
                    if any(plo)
                    else 0
                )
                if cost_here + pl0 + lb1 >= best:
                    continue
                pl1 = (
                    _solve_adaptive_qrom_dp(
                        phi, k - 1, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=False
                    )[0]
                    if any(phi)
                    else 0
                )
                if cost_here + pl0 + pl1 < best:
                    c0 = opt(plo, k - 1, False) if any(plo) else 0
                    c1 = opt(phi, k - 1, False) if any(phi) else 0
                    tot = cost_here + c0 + c1
                    if tot < best:
                        best = tot
                        best_action = ("parity_split", piv, pcnots, plo, phi)
                        if best == lb:
                            node_cache[key] = best
                            node_actions[key] = best_action
                            return best

        if (not is_top) and 3 <= k <= 8 and u < n and best > lb:
            cand_bases: list[tuple[tuple[tuple[int, int], ...], tuple[int, ...], int]] = []
            if u <= n // 2:
                mb = _gf2_match_dir_basis(cur_t, k)
                tm = _gf2_remap_table_from_dir_basis(cur_t, k, mb)
                if tm != cur_t:
                    mfwd = tuple(_gf2_dir_basis_to_cnot_gates(mb, k))
                    ec_m, _ = _solve_adaptive_qrom_dp(
                        tm, k, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=False
                    )
                    cand_bases.append((mfwd, tm, ec_m))
            if k <= 5:
                for tgt in range(k):
                    mt = 1 << tgt
                    for ctrl in range(k):
                        if tgt == ctrl:
                            continue
                        mc = 1 << ctrl
                        nxt = tuple(cur_t[x ^ mt] if (x & mc) else cur_t[x] for x in range(n))
                        ec_1, _ = _solve_adaptive_qrom_dp(
                            nxt, k, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=False
                        )
                        cand_bases.append((((ctrl, tgt),), nxt, ec_1))
            else:
                sc_cands: list[tuple[int, int, int, tuple[int, ...]]] = []
                for tgt in range(k):
                    mt = 1 << tgt
                    for ctrl in range(k):
                        if tgt == ctrl:
                            continue
                        mc = 1 << ctrl
                        nxt = tuple(cur_t[x ^ mt] if (x & mc) else cur_t[x] for x in range(n))
                        sc, _ = _solve_adaptive_qrom_dp(nxt, k, exact_max_bits=3, is_top=False)
                        sc_cands.append((sc, ctrl, tgt, nxt))
                sc_cands.sort(key=lambda it: (it[0], it[1], it[2]))
                for _, ctrl, tgt, nxt in sc_cands[:4]:
                    ec_1, _ = _solve_adaptive_qrom_dp(
                        nxt, k, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=False
                    )
                    cand_bases.append((((ctrl, tgt),), nxt, ec_1))

            cand_bases.sort(key=lambda item: item[2])
            seen = {cur_t}
            checked = 0
            for cfwd, cnxt, ec_full in cand_bases:
                if cnxt in seen:
                    continue
                seen.add(cnxt)
                if ec_full < best or (checked < 1 and ec_full <= best + 2):
                    checked += 1
                    _, ch2 = _solve_adaptive_qrom_dp(
                        cnxt, k, exact_max_bits=_ADAPTIVE_QROM_EXACT_MAX_BITS, is_top=False
                    )
                    k2, b2 = ch2.get((cnxt, False), ("split", k - 1))
                    l2, h2 = _split_subcube_bit(cnxt, n, b2)
                    if k2 == "skip":
                        c_new = opt(l2, k - 1, False)
                    else:
                        c_new = (
                            2
                            + (opt(l2, k - 1, False) if any(l2) else 0)
                            + (opt(h2, k - 1, False) if any(h2) else 0)
                        )
                    if c_new < best:
                        best = c_new
                        best_action = ("cnots", cfwd, cnxt, k2, b2, l2, h2)
                if best == lb:
                    break

        node_cache[key] = best
        node_actions[key] = best_action
        return best

    tot_ccx = opt(mapped_root, addr_bits, True)
    if addr_bits > _ADAPTIVE_QROM_EXACT_MAX_BITS:
        lin_cost = _oracle_ccx_from_packed(mapped_root, addr_bits)
        if tot_ccx >= lin_cost:
            return lin_cost, {"mode": "linear", "base_fwd": base_fwd, "mapped_root": mapped_root}
    return tot_ccx, {"mode": "hybrid", "base_fwd": base_fwd, "mapped_root": mapped_root, "actions": node_actions}


def _adaptive_qrom_ccx(packed: Sequence[int], addr_bits: int) -> int:
    """Exact hierarchical adaptive binary-tree QROM CCX count (with `GF(2)` CNOT + parity transforms) for `compile_angle_oracle_kmx`."""
    if addr_bits == 0:
        return 0
    n_full = 1 << addr_bits
    root_t = tuple(packed[:n_full]) + (0,) * max(0, n_full - len(packed))
    return _adaptive_qrom_best_plan(root_t, addr_bits)[0]


def _adaptive_qrom_ccx_lb(packed: Sequence[int], addr_bits: int) -> int:
    """Fast sound lower bound `2 * max(0, distinct_values - 2)` on adaptive QROM CCX."""
    if addr_bits == 0:
        return 0
    n_full = 1 << addr_bits
    sub = packed[:n_full]
    uniq = set(sub)
    u = len(uniq) + (1 if len(sub) < n_full and 0 not in uniq else 0)
    return 2 * max(0, u - 2)


def _emit_cnot_list(
    ops: list[cirq.Operation],
    addr_reg: Sequence[cirq.Qid],
    active_bits: tuple[int, ...],
    cnot_pairs: tuple[tuple[int, int], ...],
    *,
    reverse: bool = False,
) -> None:
    """Emit (or uncompute in reverse) a list of local-index `CNOT(ctrl, tgt)` address gates."""
    seq = reversed(cnot_pairs) if reverse else cnot_pairs
    for c_l, t_l in seq:
        ops.append(cirq.CNOT(addr_reg[active_bits[c_l]], addr_reg[active_bits[t_l]]))


def _emit_adaptive_angle_qrom(
    ops: list[cirq.Operation],
    addr_reg: Sequence[cirq.Qid],
    anc_reg: Sequence[cirq.Qid],
    out_reg: Sequence[cirq.Qid],
    packed: Sequence[int],
    addr_bits: int,
) -> None:
    """Emit hierarchical adaptive binary-tree unary QROM (with `GF(2)` CNOT + parity transforms) using `<= addr_bits - 1` ancillas."""
    def _xor_to_out(ctrl: cirq.Qid | None, word: int) -> None:
        w = word
        while w:
            lsb = w & -w
            tq = out_reg[lsb.bit_length() - 1]
            ops.append(cirq.X(tq) if ctrl is None else cirq.CX(ctrl, tq))
            w ^= lsb

    if addr_bits == 0:
        if packed:
            _xor_to_out(None, packed[0])
        return

    n_full = 1 << addr_bits
    raw_t = tuple(packed[:n_full]) + (0,) * max(0, n_full - len(packed))
    _, plan_info = _adaptive_qrom_best_plan(raw_t, addr_bits)
    fwd_cnots = plan_info.get("base_fwd", ())
    mapped_t = plan_info.get("mapped_root", raw_t)
    mode = plan_info["mode"]
    for ctrl_b, tgt_b in fwd_cnots:
        ops.append(cirq.CNOT(addr_reg[ctrl_b], addr_reg[tgt_b]))

    if mode == "linear":
        half = 1 << (addr_bits - 1)
        msb = addr_reg[addr_bits - 1]
        lo_addr = addr_reg[: addr_bits - 1]
        ops.append(cirq.X(msb))
        isc._emit_unary_qrom(ops, msb, lo_addr, anc_reg, out_reg, mapped_t[:half])
        ops.append(cirq.X(msb))
        isc._emit_unary_qrom(ops, msb, lo_addr, anc_reg, out_reg, mapped_t[half:])
        for ctrl_b, tgt_b in reversed(fwd_cnots):
            ops.append(cirq.CNOT(addr_reg[ctrl_b], addr_reg[tgt_b]))
        return

    choices = plan_info.get("choices")
    actions = plan_info.get("actions")

    def emit_split_branch(
        parent: cirq.Qid | None,
        depth: int,
        aq: cirq.Qid,
        lo: tuple[int, ...],
        hi: tuple[int, ...],
        rem_bits: tuple[int, ...],
        is_top: bool,
    ) -> None:
        has_l = any(lo)
        has_r = any(hi)
        if is_top:
            if has_l:
                ops.append(cirq.X(aq))
                emit_node(aq, 0, lo, rem_bits, False)
                ops.append(cirq.X(aq))
            if has_r:
                emit_node(aq, 0, hi, rem_bits, False)
            return

        assert parent is not None
        cur = anc_reg[depth]
        if has_l and not has_r:
            ops.append(cirq.X(aq))
            ops.append(cirq.CCX(parent, aq, cur))
            emit_node(cur, depth + 1, lo, rem_bits, False)
            ops.append(cirq.CCX(parent, aq, cur))
            ops.append(cirq.X(aq))
        elif has_r and not has_l:
            ops.append(cirq.CCX(parent, aq, cur))
            emit_node(cur, depth + 1, hi, rem_bits, False)
            ops.append(cirq.CCX(parent, aq, cur))
        elif has_l and has_r:
            ops.append(cirq.X(aq))
            ops.append(cirq.CCX(parent, aq, cur))
            emit_node(cur, depth + 1, lo, rem_bits, False)
            ops.append(cirq.CX(parent, cur))
            emit_node(cur, depth + 1, hi, rem_bits, False)
            ops.append(cirq.X(aq))
            ops.append(cirq.CCX(parent, aq, cur))

    def emit_node(
        parent: cirq.Qid | None,
        depth: int,
        cur_t: tuple[int, ...],
        active_bits: tuple[int, ...],
        is_top: bool,
    ) -> None:
        n = len(cur_t)
        if cur_t.count(cur_t[0]) == n:
            if cur_t[0]:
                _xor_to_out(parent, cur_t[0])
            return
        common = _common_xor_word(cur_t)
        if common:
            _xor_to_out(parent, common)
            cur_t = tuple(x ^ common for x in cur_t)

        k = len(active_bits)
        if k == 1:
            aq = addr_reg[active_bits[0]]
            d0, d1 = cur_t[0], cur_t[1]
            if is_top:
                if d0:
                    ops.append(cirq.X(aq))
                    _xor_to_out(aq, d0)
                    ops.append(cirq.X(aq))
                if d1:
                    _xor_to_out(aq, d1)
                return
            assert parent is not None
            cur = anc_reg[depth]
            if d0 and not d1:
                ops.append(cirq.X(aq))
                ops.append(cirq.CCX(parent, aq, cur))
                _xor_to_out(cur, d0)
                ops.append(cirq.CCX(parent, aq, cur))
                ops.append(cirq.X(aq))
            elif d1 and not d0:
                ops.append(cirq.CCX(parent, aq, cur))
                _xor_to_out(cur, d1)
                ops.append(cirq.CCX(parent, aq, cur))
            else:
                ops.append(cirq.X(aq))
                ops.append(cirq.CCX(parent, aq, cur))
                _xor_to_out(cur, d0)
                ops.append(cirq.CX(parent, cur))
                _xor_to_out(cur, d1)
                ops.append(cirq.X(aq))
                ops.append(cirq.CCX(parent, aq, cur))
            return

        if mode == "dp":
            assert choices is not None
            kind, b = choices.get((cur_t, is_top), ("split", k - 1))
            lo, hi = _split_subcube_bit(cur_t, n, b)
            rem_bits = active_bits[:b] + active_bits[b + 1 :]
            if kind == "skip":
                emit_node(parent, depth, lo, rem_bits, is_top)
                return
            emit_split_branch(parent, depth, addr_reg[active_bits[b]], lo, hi, rem_bits, is_top)
            return

        assert actions is not None
        act = actions[(cur_t, is_top)]
        tag = act[0]
        if tag == "coord":
            _, kind, b = act
            lo, hi = _split_subcube_bit(cur_t, n, b)
            rem_bits = active_bits[:b] + active_bits[b + 1 :]
            if kind == "skip":
                emit_node(parent, depth, lo, rem_bits, is_top)
                return
            emit_split_branch(parent, depth, addr_reg[active_bits[b]], lo, hi, rem_bits, is_top)
        elif tag == "parity_skip":
            _, piv, pcnots, plo = act
            _emit_cnot_list(ops, addr_reg, active_bits, pcnots)
            rem_bits = active_bits[:piv] + active_bits[piv + 1 :]
            emit_node(parent, depth, plo, rem_bits, is_top)
            _emit_cnot_list(ops, addr_reg, active_bits, pcnots, reverse=True)
        elif tag == "parity_split":
            _, piv, pcnots, lo, hi = act
            _emit_cnot_list(ops, addr_reg, active_bits, pcnots)
            rem_bits = active_bits[:piv] + active_bits[piv + 1 :]
            emit_split_branch(parent, depth, addr_reg[active_bits[piv]], lo, hi, rem_bits, is_top)
            _emit_cnot_list(ops, addr_reg, active_bits, pcnots, reverse=True)
        elif tag == "cnots":
            _, fwd, _, k2, b2, l2, h2 = act
            _emit_cnot_list(ops, addr_reg, active_bits, fwd)
            rem_bits = active_bits[:b2] + active_bits[b2 + 1 :]
            if k2 == "skip":
                emit_node(parent, depth, l2, rem_bits, is_top)
            else:
                emit_split_branch(parent, depth, addr_reg[active_bits[b2]], l2, h2, rem_bits, is_top)
            _emit_cnot_list(ops, addr_reg, active_bits, fwd, reverse=True)
        else:
            raise ValueError(f"Unknown QROM node action tag: {tag!r}")

    emit_node(None, 0, mapped_t, tuple(range(addr_bits)), True)
    for ctrl_b, tgt_b in reversed(fwd_cnots):
        ops.append(cirq.CNOT(addr_reg[ctrl_b], addr_reg[tgt_b]))


def max_packing_factor(
    n_angles: int,
    angle_bits: int,
    max_qubits: int = MAX_ANGLE_QUBITS,
    power_of_two_only: bool = True,
) -> int:
    """Largest `k_pack` (power-of-2 by default) keeping oracle width <= `max_qubits`."""
    best = 1
    max_k = min(max(1, n_angles), max(1, max_qubits // angle_bits))
    if power_of_two_only:
        k = 1
        while k <= max(1, n_angles):
            n_words = math.ceil(n_angles / k)
            a = max(1, (n_words - 1).bit_length()) if n_words > 1 else 0
            if a + k * angle_bits + max(0, a - 1) <= max_qubits:
                best = k
                k <<= 1
            else:
                break
        return best

    for k in range(max_k, 0, -1):
        n_words = math.ceil(n_angles / k)
        a = max(1, (n_words - 1).bit_length()) if n_words > 1 else 0
        if a + k * angle_bits + max(0, a - 1) <= max_qubits:
            return k
    return 1


def _leaf_packing_candidates(
    q_ints: Sequence[int],
    angle_bits: int,
    max_qubits: int = MAX_ANGLE_QUBITS,
    power_of_two_only: bool = False,
) -> list[tuple[int, int, int, int, list[int], int]]:
    """Return feasible `(tot_q, lin_ccx, lb_ccx, k_pack, packed, addr_bits)` tuples."""
    n_angles = max(1, len(q_ints))
    max_k = min(n_angles, max(1, max_qubits // angle_bits))
    cands = (
        [1 << p for p in range(max_k.bit_length()) if (1 << p) <= max_k]
        if power_of_two_only
        else list(range(1, max_k + 1))
    )
    if not cands:
        cands = [1]

    rows: list[tuple[int, int, int, int, list[int], int]] = []
    for k in cands:
        packed, _, a = _pack_word_list(q_ints, angle_bits, k)
        tot_q = a + k * angle_bits + max(0, a - 1)
        if tot_q <= max_qubits:
            rows.append((tot_q, _oracle_ccx_from_packed(packed, a), _adaptive_qrom_ccx_lb(packed, a), k, packed, a))
    if not rows:
        packed, _, a = _pack_word_list(q_ints, angle_bits, 1)
        rows.append(
            (a + angle_bits + max(0, a - 1), _oracle_ccx_from_packed(packed, a), _adaptive_qrom_ccx_lb(packed, a), 1, packed, a)
        )
    return rows


def _leaf_packing_options(
    q_ints: Sequence[int],
    angle_bits: int,
    max_qubits: int = MAX_ANGLE_QUBITS,
    power_of_two_only: bool = False,
    *,
    adaptive: bool = True,
) -> list[tuple[int, int, int]]:
    """Return feasible `(tot_q, ccx, k_pack)` triples within `max_qubits` for one leaf."""
    rows = _leaf_packing_candidates(q_ints, angle_bits, max_qubits, power_of_two_only)
    if not adaptive:
        return [(tot_q, lin_ccx, k) for tot_q, lin_ccx, _, k, _, _ in rows]
    return [(tot_q, _adaptive_qrom_ccx(packed, a), k) for tot_q, _, _, k, packed, a in rows]


def optimal_k_pack(
    q_ints: Sequence[int],
    angle_bits: int,
    max_qubits: int = MAX_ANGLE_QUBITS,
    power_of_two_only: bool = False,
) -> int:
    """Pick feasible `k_pack` minimizing exact `Q * CCX` for quantized `q_ints` <= `max_qubits`."""
    rows = _leaf_packing_candidates(q_ints, angle_bits, max_qubits, power_of_two_only)
    # Seed tight upper bound from best linear packing, skipping candidates whose LB cannot beat it.
    best_lin = min(rows, key=lambda r: (r[0] * max(1, r[1]), r[1], r[0], r[3]))
    ordered = [best_lin] + [r for r in reversed(rows) if r[3] != best_lin[3]]
    best_key: tuple[int, int, int, int] | None = None
    best_k = 1
    for tot_q, lin_ccx, lb_ccx, k, packed, a in ordered:
        if best_key is not None and tot_q * max(1, lb_ccx) > best_key[0]:
            continue
        ccx = _adaptive_qrom_ccx(packed, a) if best_key is None or lb_ccx <= lin_ccx else lin_ccx
        key = (tot_q * max(1, ccx), ccx, tot_q, k)
        if best_key is None or key < best_key:
            best_key = key
            best_k = k
    return best_k


def optimal_bundle_k_packs(
    q_ints_list: Sequence[Sequence[int]],
    angle_bits: int,
    max_qubits: int = MAX_ANGLE_QUBITS,
    power_of_two_only: bool = False,
) -> list[int]:
    """Globally minimize `max_l(Q_l) * sum_l(CCX_l)` across all leaves subject to `<= max_qubits`."""
    if not q_ints_list:
        return []
    per_leaf_cands = [
        _leaf_packing_candidates(qi, angle_bits, max_qubits, power_of_two_only) for qi in q_ints_list
    ]
    caps = sorted({r[0] for cands in per_leaf_cands for r in cands})

    # Seed upper bound from exact linear best bundle and explore sharpest linear caps first.
    lin_caps: list[tuple[tuple[int, int, int], int, list[int]]] = []
    for cap in caps:
        tot_lin = 0
        true_max_q = 0
        ks_lin: list[int] = []
        for cands in per_leaf_cands:
            lin_b, qt_b, _, k_b = min(
                ((r[1], r[0], r[2], r[3]) for r in cands if r[0] <= cap),
                key=lambda o: (o[0], o[1], o[3]),
            )
            ks_lin.append(k_b)
            tot_lin += lin_b
            true_max_q = max(true_max_q, qt_b)
        lin_caps.append(((true_max_q * max(1, tot_lin), tot_lin, true_max_q), cap, ks_lin))

    lin_caps.sort(key=lambda item: item[0])
    best_key, _, best_ks = lin_caps[0]
    adp_cache: dict[tuple[int, int], int] = {}

    def _eval_cap(cap_val: int) -> None:
        nonlocal best_key, best_ks
        elig_lists = [[r for r in cands if r[0] <= cap_val] for cands in per_leaf_cands]
        base_sum_lb = sum(min(r[2] for r in elig) for elig in elig_lists)
        cap_excesses = [
            min(r[2] for r in elig if r[0] == cap_val) - min(r[2] for r in elig)
            for elig in elig_lists
            if any(r[0] == cap_val for r in elig)
        ]
        if not cap_excesses:
            return
        if cap_val * max(1, base_sum_lb + min(cap_excesses)) > best_key[0]:
            return

        ks: list[int] = []
        tot_ccx = 0
        true_max_q = 0
        for leaf_i, elig in enumerate(elig_lists):
            # Tighten leaf upper bound from cached/linear counts before skipping high-LB small k.
            best_row = None
            best_leaf_key: tuple[int, int, int] | None = None
            ub_ccx = min(adp_cache.get((leaf_i, r[3]), r[1]) for r in elig)
            for tot_q, lin_ccx, lb_ccx, k, packed, a in reversed(elig):
                cached = adp_cache.get((leaf_i, k))
                if cached is None:
                    if lb_ccx > ub_ccx:
                        continue
                    cached = _adaptive_qrom_ccx(packed, a)
                    adp_cache[(leaf_i, k)] = cached
                if cached < ub_ccx:
                    ub_ccx = cached
                cand_key = (cached, tot_q, k)
                if best_leaf_key is None or cand_key < best_leaf_key:
                    best_leaf_key = cand_key
                    best_row = (cached, tot_q, k)
            assert best_row is not None
            ccx_b, qt_b, k_b = best_row
            ks.append(k_b)
            tot_ccx += ccx_b
            true_max_q = max(true_max_q, qt_b)
        key = (true_max_q * max(1, tot_ccx), tot_ccx, true_max_q)
        if key < best_key:
            best_key = key
            best_ks = ks

    # Seed tight upper bound from the winning linear cap first, then prune remaining caps exactly.
    _eval_cap(lin_caps[0][1])
    for _, cap, _ in lin_caps[1:]:
        _eval_cap(cap)
    return best_ks


def compile_angle_oracle_kmx(
    leaf_index: int,
    angles_rad: np.ndarray,
    angle_bits: int = 16,
    k_pack: int | None = None,
    max_qubits: int = MAX_ANGLE_QUBITS,
    power_of_two_pack: bool = False,
) -> CompiledAngleOracle:
    """Compile a clean reversible `angle_k_<i>.kmx` QROM strictly within `max_qubits`."""
    q_ints = quantize_angles(angles_rad, angle_bits)
    if not q_ints:
        q_ints = [0]
    n_angles = len(q_ints)

    if k_pack is None:
        k_pack = optimal_k_pack(
            q_ints, angle_bits, max_qubits=max_qubits, power_of_two_only=power_of_two_pack
        )
    if k_pack < 1:
        raise ValueError(f"k_pack must be >= 1, got {k_pack}")

    packed, n_words, addr_bits = _pack_word_list(q_ints, angle_bits, k_pack)
    out_bits = k_pack * angle_bits
    anc_bits = max(0, addr_bits - 1)
    tot_q = addr_bits + out_bits + anc_bits
    if tot_q > max_qubits:
        raise ValueError(
            f"Oracle width {tot_q} exceeds hard cap {max_qubits} "
            f"(n_angles={n_angles}, angle_bits={angle_bits}, k_pack={k_pack})"
        )

    addr_reg = [cirq.LineQubit(i) for i in range(addr_bits)]
    out_reg = [cirq.LineQubit(addr_bits + i) for i in range(out_bits)]
    anc_reg = [cirq.LineQubit(addr_bits + out_bits + i) for i in range(anc_bits)]

    ops: list[cirq.Operation] = []
    _emit_adaptive_angle_qrom(ops, addr_reg, anc_reg, out_reg, packed, addr_bits)

    circuit = cirq.Circuit(ops)
    registers = {"addr": addr_reg, "out": out_reg}
    if anc_reg:
        registers["anc"] = anc_reg
    kmx_text, stats = kmx.cirq_to_kmx(circuit, registers=registers, max_qubits=max_qubits)
    return CompiledAngleOracle(
        leaf_index=leaf_index,
        n_angles=n_angles,
        angle_bits=angle_bits,
        k_pack=k_pack,
        n_words=n_words,
        addr_bits=addr_bits,
        packed_words=tuple(packed),
        circuit=circuit,
        registers=registers,
        kmx_text=kmx_text,
        stats=stats,
    )


def verify_angle_oracle_exhaustive(oracle: CompiledAngleOracle) -> bool:
    """Exhaustively verify every address `0..2^addr_bits - 1` and strict `|0>` ancillas."""
    n_cases = 1 << oracle.addr_bits
    a = oracle.addr_bits
    out_b = oracle.k_pack * oracle.angle_bits
    out_mask = (1 << out_b) - 1
    for idx in range(n_cases):
        end = kmx.simulate_reversible_kmx(oracle.kmx_text, idx)
        if (end & ((1 << a) - 1)) != idx:
            return False
        if ((end >> a) & out_mask) != oracle.packed_words[idx]:
            return False
        if (end >> (a + out_b)) != 0:
            return False
    return True


def _greedy_qr_perm(
    u: np.ndarray,
    prune_tol: float,
    *,
    mode: str = "last_nz",
) -> tuple[int, ...]:
    """Select remaining eigenvector columns dynamically via simulated bottom-up Givens QR."""
    m = u.shape[0]
    work = u.copy()
    perm: list[int] = []
    remaining = list(range(m))
    thr = max(prune_tol, 1e-12)
    prune_sim = mode in ("nnz_span", "nobubble_nnz", "bottom_zeros_max")
    for col in range(m - 1):
        best_c = remaining[0]
        best_key: tuple[float, ...] | None = None
        for c in remaining:
            vec = work[col:, c]
            av = np.abs(vec)
            nz = np.flatnonzero(av > thr)
            first_nz = int(nz[0]) if nz.size else 0
            last_nz = int(nz[-1]) if nz.size else 0
            nnz = int(nz.size)
            tail_e = float(np.dot(vec[1:], vec[1:]))
            diag = float(av[0])
            if mode == "last_nz":
                key = (float(last_nz), float(nnz), round(tail_e, 14), -diag)
            elif mode == "nnz_span":
                key = (float(nnz), float(last_nz - first_nz), float(last_nz), -diag)
            elif mode == "nobubble_nnz":
                key = (0.0 if diag > thr else 1.0, float(nnz), float(last_nz), round(tail_e, 12))
            elif mode == "bottom_zeros_max":
                key = (float(last_nz), float(first_nz), float(nnz), round(tail_e, 12))
            else:
                key = (round(tail_e, 14), float(last_nz), float(nnz), -diag)
            if best_key is None or key < best_key:
                best_key = key
                best_c = c
        perm.append(best_c)
        remaining.remove(best_c)
        # Apply bottom-up Givens rotations to zero column `best_c` below `col`,
        # propagating fill-in to remaining columns before picking `col + 1`.
        for row in range(m - 1, col, -1):
            a = float(work[row - 1, best_c])
            b = float(work[row, best_c])
            if prune_sim:
                if abs(b) < thr and (a >= 0.0 or abs(a) < thr):
                    continue
                th = math.atan2(b, a)
                c_rot, s_rot = math.cos(th), math.sin(th)
                r = c_rot * a + s_rot * b
            else:
                if abs(b) <= 1e-15:
                    continue
                r = math.hypot(a, b)
                c_rot = a / r
                s_rot = b / r
            r_hi = work[row - 1, remaining].copy()
            r_lo = work[row, remaining].copy()
            work[row - 1, remaining] = c_rot * r_hi + s_rot * r_lo
            work[row, remaining] = -s_rot * r_hi + c_rot * r_lo
            work[row - 1, best_c] = r
            work[row, best_c] = 0.0
    perm.append(remaining[0])
    return tuple(perm)


def _col_aligned_candidates(u: np.ndarray, w: np.ndarray, prune_tol: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build exact-`L_t` invariant column-permuted + sign-aligned `SO(M)` candidates."""
    m = u.shape[0]
    au = np.abs(u)
    u2 = u * u
    above = (au > max(prune_tol, 5e-3)).astype(np.float64)

    c_abs = -au.T
    c_td = np.zeros((m, m), dtype=np.float64)
    c_t2 = np.zeros((m, m), dtype=np.float64)
    c_tm = np.zeros((m, m), dtype=np.float64)
    for c in range(m):
        rw1 = np.arange(1, m - c, dtype=np.float64)
        rw2 = rw1 * rw1
        c_td[c, :] = np.sum(rw1[:, None] * u2[c + 1 :, :], axis=0) - u2[c, :]
        c_t2[c, :] = np.sum(rw2[:, None] * u2[c + 1 :, :], axis=0) - u2[c, :]
        c_tm[c, :] = np.sum(rw2[:, None] * (above[c + 1 :, :] * au[c + 1 :, :]), axis=0) - au[c, :]

    perms: list[tuple[int, ...]] = [
        tuple(int(c) for c in linear_sum_assignment(cost)[1])
        for cost in (c_abs, c_td, c_t2, c_tm)
    ]
    for qmode in ("last_nz", "tail_e", "nnz_span", "nobubble_nnz", "bottom_zeros_max"):
        perms.append(_greedy_qr_perm(u, prune_tol, mode=qmode))

    cands: list[tuple[np.ndarray, np.ndarray]] = []
    seen_perms: set[tuple[int, ...]] = set()
    for key in perms:
        if key in seen_perms:
            continue
        seen_perms.add(key)
        col_ind = list(key)
        u_al = u[:, col_ind].copy()
        for c in range(m - 1):
            if u_al[c, c] < 0.0:
                u_al[:, c] *= -1.0
        u_al = _ensure_so(u_al)
        cands.append((u_al, w[col_ind].copy()))
    return cands


def _eliminate_col_step(w_mat: np.ndarray, col: int, entry_tol: float) -> list[float]:
    """Apply in-place bottom-up Givens rotations on `w_mat` matching `ssq.decompose_givens_so`."""
    m = w_mat.shape[0]
    thetas: list[float] = []
    for r in range(m - 1, col, -1):
        a = float(w_mat[r - 1, col])
        b = float(w_mat[r, col])
        if abs(b) < entry_tol and (a >= 0.0 or abs(a) < entry_tol):
            thetas.append(0.0)
            continue
        th = math.atan2(b, a)
        cr, sr = math.cos(th), math.sin(th)
        hi = cr * w_mat[r - 1, col:] + sr * w_mat[r, col:]
        lo = -sr * w_mat[r - 1, col:] + cr * w_mat[r, col:]
        w_mat[r - 1, col:] = hi
        w_mat[r, col:] = lo
        thetas.append(th)
    return thetas


def _pack_suffix_from(
    packed_base: Sequence[int],
    q_suf: Sequence[int],
    off_i: int,
    angle_bits: int,
    k_pack: int,
) -> list[int]:
    """Rebuild only packed QROM words at/after `off_i // k_pack`, preserving prefix words."""
    n_angles = off_i + len(q_suf)
    n_words = math.ceil(n_angles / k_pack)
    addr_bits = (n_words - 1).bit_length() if n_words > 1 else 0
    padded_len = 1 << addr_bits
    blk_start = off_i // k_pack
    out = list(packed_base[:blk_start])
    rem_slot = off_i % k_pack
    if blk_start < padded_len:
        word0 = (packed_base[blk_start] & ((1 << (rem_slot * angle_bits)) - 1)) if rem_slot else 0
        for slot in range(rem_slot, k_pack):
            ai = blk_start * k_pack + slot
            if ai < n_angles:
                word0 |= q_suf[ai - off_i] << (slot * angle_bits)
        out.append(word0)
    for wi in range(blk_start + 1, padded_len):
        word = 0
        base_s = wi * k_pack - off_i
        for slot in range(k_pack):
            idx = base_s + slot
            if idx < len(q_suf):
                word |= q_suf[idx] << (slot * angle_bits)
        out.append(word)
    return out


def _refine_col_swaps_prefix(
    u_init: np.ndarray,
    w_init: np.ndarray,
    angle_bits: int,
    prune_tol: float,
    k_target: int,
    max_dist: int = 10,
    min_dist: int = 1,
    passes: int = 2,
    move: str = "swap",
) -> tuple[np.ndarray, np.ndarray]:
    """Refine eigenvector column order + signs locally via prefix-cached swap, insert, or rinsert."""
    if move not in ("swap", "insert", "rinsert"):
        raise ValueError(f"move must be 'swap', 'insert', or 'rinsert', got {move!r}")
    m = u_init.shape[0]
    entry_tol = max(prune_tol, 1e-15)
    scale = (1 << angle_bits) / (2.0 * math.pi)
    mod = 1 << angle_bits
    drot = _scipy_blas.drot
    atan2, cos, sin = math.atan2, math.cos, math.sin

    def givens_sub_arr(arr: np.ndarray) -> list[int]:
        ms = arr.shape[0]
        if ms < 20:
            rows = arr.tolist()
            q_out: list[int] = []
            append = q_out.append
            for c in range(ms - 1):
                for r in range(ms - 1, c, -1):
                    row_hi = rows[r - 1]
                    row_lo = rows[r]
                    a = row_hi[c]
                    b = row_lo[c]
                    if abs(b) < entry_tol and (a >= 0.0 or abs(a) < entry_tol):
                        append(0)
                        continue
                    th = atan2(b, a)
                    cr, sr = cos(th), sin(th)
                    for col_k in range(c, ms):
                        hk = row_hi[col_k]
                        lk = row_lo[col_k]
                        row_hi[col_k] = cr * hk + sr * lk
                        row_lo[col_k] = -sr * hk + cr * lk
                    append(0 if abs(th) < prune_tol else int(round(th * scale)) % mod)
            return q_out

        # Use in-place BLAS drot with native-float column list scans (`~2.6x` faster, bit-exact).
        q_out = []
        append = q_out.append
        row_views = [arr[r] for r in range(ms)]
        for c in range(ms - 1):
            col = arr[c:, c].tolist()
            n_el = ms - c - 1
            c1 = c + 1
            b = col[n_el]
            for idx in range(n_el, 0, -1):
                a = col[idx - 1]
                if abs(b) < entry_tol and (a >= 0.0 or abs(a) < entry_tol):
                    append(0)
                    b = a
                    continue
                th = atan2(b, a)
                cr, sr = cos(th), sin(th)
                r = c + idx
                if n_el > 0:
                    drot(row_views[r - 1], row_views[r], cr, sr, n_el, c1, 1, c1, 1, True, True)
                b = cr * a + sr * b
                append(0 if abs(th) < prune_tol else int(round(th * scale)) % mod)
        return q_out

    def block_z2(seq: Sequence[int]) -> int:
        z2 = 0
        for b in range(0, len(seq), k_target):
            zc = seq[b : b + k_target].count(0)
            z2 += zc * zc
        return z2

    u_cur = u_init.copy()
    w_cur = w_init.copy()
    q_cur = givens_sub_arr(np.array(u_cur, dtype=np.float64, copy=True, order="C"))
    pk_cur, _, a_bits = _pack_word_list(q_cur, angle_bits, k_target)
    best_score = (_oracle_ccx_from_packed(pk_cur, a_bits), -block_z2(q_cur), -q_cur.count(0))

    for _ in range(passes):
        w_pref = u_cur.copy()
        pass_improved = False
        for i in range(m - 1):
            off_i = i * (2 * m - 1 - i) // 2
            pref_zeros = q_cur[:off_i].count(0)
            blk_off = (off_i // k_target) * k_target
            pref_z2 = block_z2(q_cur[:blk_off])
            tail_head = q_cur[blk_off:off_i]
            sub_arr = w_pref[i:, i:]
            ms = sub_arr.shape[0]
            best_j = -1
            best_q_suf: list[int] | None = None
            best_pk: list[int] | None = None
            best_flips = (False, False)
            j_start = i + max(min_dist, 2 if move in ("insert", "rinsert") else 1)
            for j in range(j_start, min(m, i + 1 + max_dist)):
                dj = j - i
                if move == "insert":
                    lperm = [dj, *range(dj), *range(dj + 1, ms)]
                    arr = np.array(sub_arr[:, lperm], dtype=np.float64, copy=True, order="C")
                    fi = bool(arr[0, 0] < 0.0)
                    if fi:
                        arr[:, 0] *= -1.0
                    fj = False
                elif move == "rinsert":
                    lperm = [*range(1, dj + 1), 0, *range(dj + 1, ms)]
                    arr = np.array(sub_arr[:, lperm], dtype=np.float64, copy=True, order="C")
                    fi = bool(arr[0, 0] < 0.0)
                    if fi:
                        arr[:, 0] *= -1.0
                    fj = False
                else:
                    arr = np.array(sub_arr, dtype=np.float64, copy=True, order="C")
                    arr[:, [0, dj]] = arr[:, [dj, 0]]
                    fi = bool(arr[0, 0] < 0.0)
                    if fi:
                        arr[:, 0] *= -1.0
                    fj = bool(j < m - 1 and arr[dj, dj] < 0.0)
                    if fj:
                        arr[:, dj] *= -1.0
                q_suf = givens_sub_arr(arr)
                pk = _pack_suffix_from(pk_cur, q_suf, off_i, angle_bits, k_target)
                z2_val = pref_z2 + block_z2(tail_head + q_suf)
                sc = (_oracle_ccx_from_packed(pk, a_bits), -z2_val, -(pref_zeros + q_suf.count(0)))
                if sc < best_score:
                    best_score = sc
                    best_j = j
                    best_q_suf = q_suf
                    best_pk = pk
                    best_flips = (fi, fj)
            if best_j != -1 and best_q_suf is not None and best_pk is not None:
                if move == "insert":
                    perm = [*range(i), best_j, *range(i, best_j), *range(best_j + 1, m)]
                    u_cur = u_cur[:, perm]
                    w_cur = w_cur[perm]
                    w_pref = w_pref[:, perm]
                elif move == "rinsert":
                    perm = [*range(i), *range(i + 1, best_j + 1), i, *range(best_j + 1, m)]
                    u_cur = u_cur[:, perm]
                    w_cur = w_cur[perm]
                    w_pref = w_pref[:, perm]
                else:
                    u_cur[:, [i, best_j]] = u_cur[:, [best_j, i]]
                    w_cur[[i, best_j]] = w_cur[[best_j, i]]
                    w_pref[:, [i, best_j]] = w_pref[:, [best_j, i]]
                if best_flips[0]:
                    u_cur[:, i] *= -1.0
                    w_pref[:, i] *= -1.0
                if best_flips[1]:
                    u_cur[:, best_j] *= -1.0
                    w_pref[:, best_j] *= -1.0
                q_cur = q_cur[:off_i] + best_q_suf
                pk_cur = best_pk
                pass_improved = True
            _eliminate_col_step(w_pref, i, entry_tol)
        if not pass_improved:
            break
    return _ensure_so(u_cur), w_cur


def _prepare_leaf_oracles_data(
    fact: DFFactorization,
    angle_bits: int,
    use_rcm: bool,
    prune_tol: float,
    max_qubits: int = MAX_ANGLE_QUBITS,
    sync_u_to_oracle: bool = True,
    target_k: int | None = None,
    refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[list[int]], float, int, int]:
    """Prepare basis-preserving eigenvector alignments, pruned Givens angles, and error stats."""
    m = fact.n_orbitals
    u_export = np.zeros_like(fact.u_mats)
    w_export = np.zeros_like(fact.w_eigs)
    leaf_angles: list[np.ndarray] = []
    q_ints_list: list[list[int]] = []
    max_u_recon_err = 0.0
    pruned_total = 0
    raw_total = 0
    entry_tol = max(prune_tol, 1e-15)

    for t_idx in range(fact.n_leaves):
        u_raw = fact.u_mats[t_idx]
        w_raw = fact.w_eigs[t_idx]
        cands = _col_aligned_candidates(u_raw, w_raw, prune_tol) if use_rcm else [(u_raw, w_raw)]

        def _eval_cand(u_cand: np.ndarray, w_cand: np.ndarray):
            rots = ssq.decompose_givens_so(u_cand, entry_tol=entry_tol)
            pruned_rots = [
                (r_i, r_j, 0.0 if abs(th) < prune_tol else th) for r_i, r_j, th in rots
            ]
            angles = np.array([th for _, _, th in pruned_rots], dtype=np.float64)
            qi = quantize_angles(angles, angle_bits)
            opts = _leaf_packing_options(qi, angle_bits, max_qubits=max_qubits, adaptive=False)
            match = [o for o in opts if o[2] == target_k] if target_k is not None else []
            best_qt, best_ccx, best_k = (
                match[0] if match else min(opts, key=lambda o: (o[0] * max(1, o[1]), o[0]))
            )
            est_cost = best_qt * max(1, best_ccx)
            pruned_cnt = int(np.sum(angles == 0.0))
            return ((est_cost, -pruned_cnt), u_cand, w_cand, angles, qi, pruned_rots, pruned_cnt, len(rots), best_k)

        evaluated = sorted((_eval_cand(uc, wc) for uc, wc in cands), key=lambda c: c[0])
        best_choice = evaluated[0]
        if refine and use_rcm and prune_tol > 0.0:
            refined_pool = [best_choice]
            for cand_item in evaluated[:4]:
                u_ref, w_ref = _refine_col_swaps_prefix(
                    cand_item[1],
                    cand_item[2],
                    angle_bits,
                    prune_tol,
                    k_target=cand_item[8],
                    passes=4,
                )
                refined_pool.append(_eval_cand(u_ref, w_ref))
            refined_pool.sort(key=lambda c: c[0])

            def _post_move_step(cur_choice, post_move: str, post_max_dist: int, post_min_dist: int = 1):
                u_ins, w_ins = _refine_col_swaps_prefix(
                    cur_choice[1],
                    cur_choice[2],
                    angle_bits,
                    prune_tol,
                    k_target=cur_choice[8],
                    max_dist=post_max_dist,
                    min_dist=post_min_dist,
                    passes=1,
                    move=post_move,
                )
                ins_refined = _eval_cand(u_ins, w_ins)
                if ins_refined[0] < cur_choice[0]:
                    return ins_refined, True
                return cur_choice, False

            # Short-polish top-3 distinct refined candidates before locking the winner,
            # so plateaued swap-refinement ties can still unlock better insert/rinsert paths.
            best_choice = refined_pool[0]
            polished_count = 0
            for cand_r in refined_pool:
                if polished_count >= 3:
                    break
                if polished_count > 0 and np.array_equal(cand_r[1], best_choice[1]):
                    continue
                polished_count += 1
                cur = cand_r
                for mv, md in (("insert", 8), ("rinsert", 8), ("swap", 10)):
                    cur, _ = _post_move_step(cur, mv, md)
                if cur[0] < best_choice[0]:
                    best_choice = cur

            # Escalate short -> mid -> wide -> long-range polish with incremental min_dist skipping.
            prev_converged = False
            prev_swap = 0
            prev_ins = 0
            for md_swap, md_ins in ((10, 8), (14, 12), (18, 14), (24, 18)):
                tier_converged = False
                for rnd in range(3):
                    d0_swap = (prev_swap + 1) if (rnd == 0 and prev_converged) else 1
                    d0_ins = (prev_ins + 1) if (rnd == 0 and prev_converged) else 1
                    changed = False
                    for mv, md, d0 in (
                        ("insert", md_ins, d0_ins),
                        ("rinsert", md_ins, d0_ins),
                        ("swap", md_swap, d0_swap),
                    ):
                        best_choice, step_ch = _post_move_step(best_choice, mv, md, d0)
                        changed = changed or step_ch
                    if not changed:
                        tier_converged = True
                        break
                prev_converged = tier_converged
                prev_swap, prev_ins = md_swap, md_ins

            def _adp_choice_key(choice_item: tuple) -> tuple[int, int, int, int]:
                qi_c = choice_item[4]
                k_c = (
                    target_k
                    if target_k is not None
                    else optimal_k_pack(qi_c, angle_bits, max_qubits=max_qubits)
                )
                pk_c, _, a_c = _pack_word_list(qi_c, angle_bits, k_c)
                ccx_c = _adaptive_qrom_ccx(pk_c, a_c)
                qt_c = a_c + k_c * angle_bits + max(0, a_c - 1)
                return (qt_c * max(1, ccx_c), ccx_c, qt_c, -choice_item[6])

            if evaluated[0][4] != best_choice[4] and _adp_choice_key(evaluated[0]) < _adp_choice_key(best_choice):
                best_choice = evaluated[0]

        _, u_cand_best, w_best, angles_best, qi_best, pruned_rots_best, pruned_cnt, n_rots, _ = best_choice
        u_eff_best = _ensure_so(ssq.reconstruct_givens_so(m, pruned_rots_best, angle_bits=angle_bits))
        recon_err_best = float(np.linalg.norm(u_cand_best - u_eff_best, ord=2))
        raw_total += n_rots
        pruned_total += pruned_cnt
        if recon_err_best > max_u_recon_err:
            max_u_recon_err = recon_err_best
        w_export[t_idx] = w_best
        u_export[t_idx] = u_eff_best if sync_u_to_oracle else u_cand_best
        leaf_angles.append(angles_best)
        q_ints_list.append(qi_best)

    return u_export, w_export, leaf_angles, q_ints_list, max_u_recon_err, pruned_total, raw_total


def _bundle_q_ccx(
    q_ints_list: Sequence[Sequence[int]],
    angle_bits: int,
    ks: Sequence[int],
) -> tuple[int, int]:
    max_q = 0
    tot_ccx = 0
    for qi, k in zip(q_ints_list, ks):
        packed, _, a = _pack_word_list(qi, angle_bits, k)
        q_tot = a + k * angle_bits + max(0, a - 1)
        ccx = _adaptive_qrom_ccx(packed, a)
        max_q = max(max_q, q_tot)
        tot_ccx += ccx
    return max_q, tot_ccx


def _prepare_bundle_leaf_oracles(
    fact: DFFactorization,
    angle_bits: int,
    use_rcm: bool,
    prune_tol: float,
    k_pack: int | None = None,
    max_qubits: int = MAX_ANGLE_QUBITS,
    sync_u_to_oracle: bool = True,
    power_of_two_pack: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[list[int]], list[int], float, int, int, int, int]:
    """Select bundle-k-aware leaf eigenvector alignments + packing factors minimizing `max_Q * sum_CCX`."""
    if k_pack is not None:
        prep = _prepare_leaf_oracles_data(
            fact, angle_bits, use_rcm, prune_tol, max_qubits, sync_u_to_oracle, target_k=k_pack, refine=True
        )
        ks = [k_pack] * fact.n_leaves
        mq, tc = _bundle_q_ccx(prep[3], angle_bits, ks)
        return (*prep[:4], ks, *prep[4:], mq, tc)

    base = _prepare_leaf_oracles_data(
        fact, angle_bits, use_rcm, prune_tol, max_qubits, sync_u_to_oracle, refine=False
    )
    base_ks = optimal_bundle_k_packs(base[3], angle_bits, max_qubits, power_of_two_only=power_of_two_pack)
    base_mq, base_tc = _bundle_q_ccx(base[3], angle_bits, base_ks)
    if not (use_rcm and prune_tol > 0.0):
        return (*base[:4], base_ks, *base[4:], base_mq, base_tc)

    # Identify dominant k plus any adjacent feasible uniform k within 3% of unrefined cost.
    k_counts: dict[int, int] = {}
    for k in base_ks:
        k_counts[k] = k_counts.get(k, 0) + 1
    k_mode = max(k_counts, key=lambda k: k_counts[k])
    base_prod = base_mq * max(1, base_tc)
    n_ang = fact.n_orbitals * (fact.n_orbitals - 1) // 2
    max_k_feas = max_packing_factor(n_ang, angle_bits, max_qubits, power_of_two_only=power_of_two_pack)
    k_targets = [k_mode]
    for dk in (-1, 1):
        kt = k_mode + dk
        if 1 <= kt <= max_k_feas and (not power_of_two_pack or (kt & (kt - 1)) == 0):
            cand_mq, cand_tc = _bundle_q_ccx(base[3], angle_bits, [kt] * fact.n_leaves)
            if cand_mq <= max_qubits and cand_mq * max(1, cand_tc) <= 1.03 * base_prod:
                k_targets.append(kt)

    best_bundle = None
    for kt in k_targets:
        prep = _prepare_leaf_oracles_data(
            fact, angle_bits, use_rcm, prune_tol, max_qubits, sync_u_to_oracle, target_k=kt, refine=True
        )
        ks = optimal_bundle_k_packs(prep[3], angle_bits, max_qubits, power_of_two_only=power_of_two_pack)
        mq, tc = _bundle_q_ccx(prep[3], angle_bits, ks)
        score = (mq * max(1, tc), prep[4], mq)
        if best_bundle is None or score < best_bundle[0]:
            best_bundle = (score, (*prep[:4], ks, *prep[4:], mq, tc))
    assert best_bundle is not None
    return best_bundle[1]


def export_dfthcsos_bundle(
    out_dir: str | Path,
    fact: DFFactorization,
    angle_bits: int = 16,
    use_rcm: bool = True,
    prune_tol: float = 0.0,
    k_pack: int | None = None,
    e_gap_ha: float | None = None,
    enforce_floors: bool = False,
    sync_u_to_oracle: bool = True,
    power_of_two_pack: bool = False,
) -> dict:
    """Export `angle_k_0..{L-1}.kmx` (<=128Q) and `submission.npz` with all required keys."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    angle_paths: list[Path] = []
    per_leaf_packing: list[int] = []
    total_ccx = 0
    max_q = 0

    m = fact.n_orbitals
    u_export, w_export, leaf_angles, _, resolved_ks, max_u_recon_err, pruned_total, raw_total, _, _ = (
        _prepare_bundle_leaf_oracles(
            fact,
            angle_bits=angle_bits,
            use_rcm=use_rcm,
            prune_tol=prune_tol,
            k_pack=k_pack,
            max_qubits=MAX_ANGLE_QUBITS,
            sync_u_to_oracle=sync_u_to_oracle,
            power_of_two_pack=power_of_two_pack,
        )
    )
    for t_idx, angles in enumerate(leaf_angles):
        oracle = compile_angle_oracle_kmx(
            leaf_index=t_idx,
            angles_rad=angles,
            angle_bits=angle_bits,
            k_pack=resolved_ks[t_idx],
            max_qubits=MAX_ANGLE_QUBITS,
            power_of_two_pack=power_of_two_pack,
        )
        ap = out_p / f"angle_k_{t_idx}.kmx"
        ap.write_text(oracle.kmx_text, encoding="utf-8")
        angle_paths.append(ap)
        per_leaf_packing.append(oracle.k_pack)
        total_ccx += oracle.stats.ccx_count
        max_q = max(max_q, oracle.stats.num_qubits)

    edges = []
    for node in range(fact.n_leaves):
        left, right = 2 * node + 1, 2 * node + 2
        if left < fact.n_leaves:
            edges.append((node, left))
        if right < fact.n_leaves:
            edges.append((node, right))
    tree_edges = (
        np.array(edges, dtype=np.int32).reshape(-1, 2)
        if edges
        else np.zeros((0, 2), dtype=np.int32)
    )

    h1_i = np.array([fact.const_shift], dtype=np.float64)
    h2_i = fact.leaf_signs.copy()
    hsym_lower = np.zeros((m, m), dtype=np.float64)
    np.fill_diagonal(hsym_lower, np.diag(fact.h1_shifted))

    npz_path = out_p / "submission.npz"
    np.savez_compressed(
        npz_path,
        U=u_export,
        W=w_export,
        H2_I=h2_i,
        H1_I=h1_i,
        Hsym_lower=hsym_lower,
        tree_edges=tree_edges,
    )

    lam = fact.lambda_shifted
    lambda_eff = None
    cost_est = None
    if e_gap_ha is not None:
        if enforce_floors:
            if e_gap_ha <= DFTHCSOS_EGAP_FLOOR_HA:
                raise ValueError(f"e_gap={e_gap_ha} <= floor {DFTHCSOS_EGAP_FLOOR_HA}")
            if lam <= DFTHCSOS_LAMBDA_FLOOR_HA:
                raise ValueError(f"lambda={lam} <= floor {DFTHCSOS_LAMBDA_FLOOR_HA}")
        lambda_eff = kmx.dfthcsos_lambda_eff(e_gap_ha, lam)
        cost_est = kmx.dfthcsos_cost(e_gap_ha, lam, total_ccx, max_q)

    return {
        "angle_paths": [str(p) for p in angle_paths],
        "npz_path": str(npz_path),
        "n_leaves": fact.n_leaves,
        "per_leaf_packing": per_leaf_packing,
        "max_angle_qubits": max_q,
        "total_angle_ccx": total_ccx,
        "lambda_raw": fact.lambda_raw,
        "lambda_shifted": lam,
        "lambda_reduction": fact.lambda_raw / max(lam, 1e-12),
        "pruned_fraction": pruned_total / max(1, raw_total),
        "max_u_recon_err": max_u_recon_err,
        "lambda_eff": lambda_eff,
        "cost_est": cost_est,
    }


def pareto_sweep_dfthcsos(
    fact: DFFactorization,
    e_gap_ha: float,
    angle_bits_list: Sequence[int] = (12, 14, 16),
    prune_tols: Sequence[float] = (0.0, 1e-4, 1e-3, 5e-3),
    max_u_err: float = 1e-2,
    use_rcm: bool = True,
    power_of_two_pack: bool = False,
) -> list[dict]:
    """Evaluate exact QROM cost & unitary reconstruction error across `(angle_bits, prune_tol)`."""
    lam = fact.lambda_shifted
    lam_eff = kmx.dfthcsos_lambda_eff(e_gap_ha, lam)
    results: list[dict] = []

    for tol in prune_tols:
        cached_ref: tuple[int, tuple[int, ...], DFFactorization] | None = None
        for ab in angle_bits_list:
            can_reuse = (
                use_rcm
                and tol > 0.0
                and cached_ref is not None
                and tol >= 2.0 * math.pi / (1 << min(ab, cached_ref[0]))
            )
            if can_reuse:
                assert cached_ref is not None
                _, prev_ks, fact_ref = cached_ref
                probe = _prepare_bundle_leaf_oracles(
                    fact_ref,
                    angle_bits=ab,
                    use_rcm=False,
                    prune_tol=tol,
                    k_pack=None,
                    max_qubits=MAX_ANGLE_QUBITS,
                    sync_u_to_oracle=False,
                    power_of_two_pack=power_of_two_pack,
                )
                if tuple(probe[4]) == prev_ks:
                    _, _, _, _, _, max_err, pruned, raw, max_q, tot_ccx = probe
                else:
                    can_reuse = False
            if not can_reuse:
                u_ref, w_ref, _, _, resolved_ks, max_err, pruned, raw, max_q, tot_ccx = (
                    _prepare_bundle_leaf_oracles(
                        fact,
                        angle_bits=ab,
                        use_rcm=use_rcm,
                        prune_tol=tol,
                        k_pack=None,
                        max_qubits=MAX_ANGLE_QUBITS,
                        sync_u_to_oracle=False,
                        power_of_two_pack=power_of_two_pack,
                    )
                )
                if use_rcm and tol > 0.0:
                    cached_ref = (ab, tuple(resolved_ks), replace(fact, u_mats=u_ref, w_eigs=w_ref))

            results.append(
                {
                    "angle_bits": ab,
                    "prune_tol": tol,
                    "max_u_recon_err": max_err,
                    "within_err_budget": max_err <= max_u_err,
                    "pruned_fraction": pruned / max(1, raw),
                    "max_angle_qubits": max_q,
                    "total_angle_ccx": tot_ccx,
                    "lambda_shifted": lam,
                    "lambda_eff": lam_eff,
                    "cost": lam_eff * float(max(1, tot_ccx)) * float(max_q),
                }
            )
    results.sort(key=lambda r: (not r["within_err_budget"], r["cost"]))
    return results
