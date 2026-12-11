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

r"""Exact gate-level reversible Cirq circuits for GF(2^m) Karatsuba mul & tower inv.

Key circuit-synthesis identity (ZERO ancillas for multiplication!):
  To XOR the product (xor_{i in A} a_i) * (xor_{j in B} b_j) into EVERY output qubit
  c_k for k in S (|S| >= 1) using EXACTLY ONE CCX (Toffoli) and ZERO ancillas:
    1. Pick pivots pa in A, pb in B, pc in S.
    2. Compute parities in-place: CNOT(a_i, a_pa) for i in A\{pa}; CNOT(b_j, b_pb) for j in B\{pb}.
    3. Pre-conjugate fanout:      CNOT(c_pc, c_k) for k in S\{pc}.
    4. Nonlinear step:            CCX(a_pa, b_pb, c_pc).
    5. Post-conjugate fanout:     CNOT(c_pc, c_k) for k in S\{pc}.
    6. Restore input parities:    CNOT(b_j, b_pb), CNOT(a_i, a_pa).

Verified result for |a>|b>|c> -> |a>|b>|c ^ (a * b)>:
  - GF(2^4):  9 CCX, 0 ancillas (12 qubits total)  — NO 2x uncompute factor!
  - GF(2^6): 18 CCX, 0 ancillas (18 qubits total)  — NO 2x uncompute factor!
  - GF(2^8): 27 CCX, 0 ancillas (24 qubits total)  — NO 2x uncompute factor!

For same-register Frobenius products (L_A x) * (L_B x) inside subfield Itoh-Tsujii inversion,
exact GF(2) ANF drops quadratic terms from Karatsuba 6->3 (k=3) and 9-><=6 (k=4) since x_i^2 = x_i!
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import cirq

import gf2_circuits as gf2c
import rs_decoder_cost as rs


def _karatsuba_terms(width: int, a_off: int = 0, b_off: int = 0) -> list[tuple[int, int, int]]:
    """Return list of (a_mask, b_mask, prod_deg_mask) bilinear AND terms over GF(2)."""
    if width == 1:
        return [(1 << a_off, 1 << b_off, 1)]
    if width == 2:
        a0, a1 = 1 << a_off, 1 << (a_off + 1)
        b0, b1 = 1 << b_off, 1 << (b_off + 1)
        return [
            (a0, b0, 0b011),          # p0 -> c0, c1
            (a1, b1, 0b110),          # p1 -> c1, c2
            (a0 | a1, b0 | b1, 0b010),  # p01 -> c1
        ]
    if width == 3:
        a0, a1, a2 = 1 << a_off, 1 << (a_off + 1), 1 << (a_off + 2)
        b0, b1, b2 = 1 << b_off, 1 << (b_off + 1), 1 << (b_off + 2)
        return [
            (a0, b0, 0b00111),          # p0 -> c0, c1, c2
            (a1, b1, 0b01110),          # p1 -> c1, c2, c3
            (a2, b2, 0b11100),          # p2 -> c2, c3, c4
            (a0 | a1, b0 | b1, 0b00010),  # p01 -> c1
            (a0 | a2, b0 | b2, 0b00100),  # p02 -> c2
            (a1 | a2, b1 | b2, 0b01000),  # p12 -> c3
        ]

    lo_w = width // 2
    hi_w = width - lo_w
    z0 = _karatsuba_terms(lo_w, a_off, b_off)
    z2 = _karatsuba_terms(hi_w, a_off + lo_w, b_off + lo_w)
    # z1 multiplies (a_lo ^ a_hi) and (b_lo ^ b_hi) of width max(lo_w, hi_w).
    mw = max(lo_w, hi_w)
    z1_raw = _karatsuba_terms(mw, 0, 0)
    terms: list[tuple[int, int, int]] = []
    for am, bm, dm in z0:
        terms.append((am, bm, dm ^ (dm << lo_w)))
    for am, bm, dm in z2:
        terms.append((am, bm, (dm << lo_w) ^ (dm << (2 * lo_w))))
    for am, bm, dm in z1_raw:
        am_full = 0
        bm_full = 0
        for bit in range(mw):
            if (am >> bit) & 1:
                if bit < lo_w:
                    am_full |= 1 << (a_off + bit)
                if bit < hi_w:
                    am_full |= 1 << (a_off + lo_w + bit)
            if (bm >> bit) & 1:
                if bit < lo_w:
                    bm_full |= 1 << (b_off + bit)
                if bit < hi_w:
                    bm_full |= 1 << (b_off + lo_w + bit)
        terms.append((am_full, bm_full, dm << lo_w))
    return terms


def _reduce_deg_mask(deg_mask: int, poly: int, m: int) -> int:
    """Fold every monomial x^d (d < 2m-1) modulo poly into an m-bit output mask."""
    out = 0
    for d in range(2 * m - 1):
        if (deg_mask >> d) & 1:
            out ^= gf2c._poly_mod(1 << d, poly, m)
    return out


def _gf_sub_mul(a: int, b: int, sub_poly: int, sub_m: int) -> int:
    res = 0
    for i in range(sub_m):
        if (b >> i) & 1:
            res ^= a << i
    top = 1 << sub_m
    for d in range(2 * sub_m - 2, sub_m - 1, -1):
        if (res >> d) & 1:
            res ^= sub_poly << (d - sub_m)
    return res & (top - 1)


def _toom3_cubic_terms(m: int, poly: int) -> list[tuple[int, int, int]] | None:
    """For m in {6, 12}, build 5-point Toom-3 over GF(2^(m/3)) bilinear terms (`15` / `45` CCX)."""
    sub_m = m // 3
    if sub_m * 3 != m or sub_m not in (2, 4):
        return None
    sub_poly = 0b111 if sub_m == 2 else 0b10011
    sub_size = 1 << sub_m
    sub_mask = sub_size - 1
    w = next(x for x in range(sub_size) if (_gf_sub_mul(x, x, sub_poly, sub_m) ^ x ^ 1) == 0)
    w2 = _gf_sub_mul(w, w, sub_poly, sub_m)

    def sub_inv(v: int) -> int:
        return next(x for x in range(1, sub_size) if _gf_sub_mul(v, x, sub_poly, sub_m) == 1)

    # Vandermonde for {0, 1, w, w^2, inf} on degree-4 poly over GF(2^sub_m).
    v_mat = [
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [1, w, w2, 1, w],
        [1, w2, w, 1, w2],
        [0, 0, 0, 0, 1],
    ]
    aug = [row[:] + [1 if i == j else 0 for j in range(5)] for i, row in enumerate(v_mat)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        ip = sub_inv(aug[col][col])
        aug[col] = [_gf_sub_mul(val, ip, sub_poly, sub_m) for val in aug[col]]
        for r in range(5):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] ^ _gf_sub_mul(fac, aug[col][j], sub_poly, sub_m) for j in range(10)]
    v_inv = [row[5:] for row in aug]

    non_cubes = [
        c for c in range(1, sub_size)
        if not any(_gf_sub_mul(x, _gf_sub_mul(x, x, sub_poly, sub_m), sub_poly, sub_m) == c for x in range(sub_size))
    ]
    sub_terms = [(am, bm, _reduce_deg_mask(dm, sub_poly, sub_m)) for am, bm, dm in _karatsuba_terms(sub_m)]
    ev_scales = ((1, 0, 0), (1, 1, 1), (1, w, w2), (1, w2, w), (0, 0, 1))

    best: tuple[int, list[tuple[int, int, int]]] | None = None
    for c_irr in non_cubes:
        c_mul = [[0] * 5 for _ in range(3)]
        for k in range(5):
            p = [v_inv[r][k] for r in range(5)]
            c_mul[0][k] = p[0] ^ _gf_sub_mul(c_irr, p[3], sub_poly, sub_m)
            c_mul[1][k] = p[1] ^ _gf_sub_mul(c_irr, p[4], sub_poly, sub_m)
            c_mul[2][k] = p[2]

        def tmul(a_v: int, b_v: int) -> int:
            a0, a1, a2 = a_v & sub_mask, (a_v >> sub_m) & sub_mask, (a_v >> (2 * sub_m)) & sub_mask
            b0, b1, b2 = b_v & sub_mask, (b_v >> sub_m) & sub_mask, (b_v >> (2 * sub_m)) & sub_mask
            ev_p = (
                (a0, b0),
                (a0 ^ a1 ^ a2, b0 ^ b1 ^ b2),
                (
                    a0 ^ _gf_sub_mul(w, a1, sub_poly, sub_m) ^ _gf_sub_mul(w2, a2, sub_poly, sub_m),
                    b0 ^ _gf_sub_mul(w, b1, sub_poly, sub_m) ^ _gf_sub_mul(w2, b2, sub_poly, sub_m),
                ),
                (
                    a0 ^ _gf_sub_mul(w2, a1, sub_poly, sub_m) ^ _gf_sub_mul(w, a2, sub_poly, sub_m),
                    b0 ^ _gf_sub_mul(w2, b1, sub_poly, sub_m) ^ _gf_sub_mul(w, b2, sub_poly, sub_m),
                ),
                (a2, b2),
            )
            ms = [_gf_sub_mul(ea, eb, sub_poly, sub_m) for ea, eb in ev_p]
            r0 = r1 = r2 = 0
            for k in range(5):
                r0 ^= _gf_sub_mul(c_mul[0][k], ms[k], sub_poly, sub_m)
                r1 ^= _gf_sub_mul(c_mul[1][k], ms[k], sub_poly, sub_m)
                r2 ^= _gf_sub_mul(c_mul[2][k], ms[k], sub_poly, sub_m)
            return r0 | (r1 << sub_m) | (r2 << (2 * sub_m))

        g0 = 0
        for g_cand in range(1, 1 << m):
            val, gp = 0, 1
            for d in range(m + 1):
                if (poly >> d) & 1:
                    val ^= gp
                gp = tmul(gp, g_cand)
            if val == 0:
                g0 = g_cand
                break
        if g0 == 0:
            return None

        root = g0
        for _ in range(m):
            phi_cols = []
            cur = 1
            for _ in range(m):
                phi_cols.append(cur)
                cur = tmul(cur, root)
            rows = [0] * m
            for r in range(m):
                for c_i in range(m):
                    if (phi_cols[c_i] >> r) & 1:
                        rows[r] |= 1 << c_i
                rows[r] |= 1 << (m + r)
            invertible = True
            for col in range(m):
                piv = next((r for r in range(col, m) if (rows[r] >> col) & 1), -1)
                if piv < 0:
                    invertible = False
                    break
                rows[col], rows[piv] = rows[piv], rows[col]
                for r in range(m):
                    if r != col and ((rows[r] >> col) & 1):
                        rows[r] ^= rows[col]
            if invertible:
                phi_inv_cols = []
                for c_i in range(m):
                    cv = 0
                    for r in range(m):
                        if (rows[r] >> (m + c_i)) & 1:
                            cv |= 1 << r
                    phi_inv_cols.append(cv)
                terms: list[tuple[int, int, int]] = []
                pop = 0
                for k, (s0, s1, s2) in enumerate(ev_scales):
                    e_rows = [0] * sub_m
                    for blk, sc in enumerate((s0, s1, s2)):
                        for bi in range(sub_m):
                            prod = _gf_sub_mul(sc, 1 << bi, sub_poly, sub_m)
                            for bo in range(sub_m):
                                if (prod >> bo) & 1:
                                    e_rows[bo] |= 1 << (sub_m * blk + bi)
                    rec_cols_poly = []
                    for bi in range(sub_m):
                        tv = (
                            _gf_sub_mul(c_mul[0][k], 1 << bi, sub_poly, sub_m)
                            | (_gf_sub_mul(c_mul[1][k], 1 << bi, sub_poly, sub_m) << sub_m)
                            | (_gf_sub_mul(c_mul[2][k], 1 << bi, sub_poly, sub_m) << (2 * sub_m))
                        )
                        cv_out = 0
                        for j in range(m):
                            if (tv >> j) & 1:
                                cv_out ^= phi_inv_cols[j]
                        rec_cols_poly.append(cv_out)
                    for am_s, bm_s, cm_s in sub_terms:
                        am_t = bm_t = cm_p = 0
                        for b in range(sub_m):
                            if (am_s >> b) & 1:
                                am_t ^= e_rows[b]
                            if (bm_s >> b) & 1:
                                bm_t ^= e_rows[b]
                            if (cm_s >> b) & 1:
                                cm_p ^= rec_cols_poly[b]
                        am_p = bm_p = 0
                        for i in range(m):
                            if (am_t & phi_cols[i]).bit_count() & 1:
                                am_p |= 1 << i
                            if (bm_t & phi_cols[i]).bit_count() & 1:
                                bm_p |= 1 << i
                        pop += am_p.bit_count() + bm_p.bit_count() + cm_p.bit_count()
                        terms.append((am_p, bm_p, cm_p))
                if best is None or pop < best[0]:
                    best = (pop, terms)
            root = tmul(root, root)
    return best[1] if best is not None else None


def _toom4_quartic_terms(m: int, poly: int) -> list[tuple[int, int, int]] | None:
    """For m == 12, build 7-point Toom-4 over GF(2^3) bilinear terms (42 CCX, 0 anc)."""
    if m != 12:
        return None
    sub_poly = 0b1011
    coeffs = (6, 3, 0, 0)
    nz5 = (1, 2, 5, 6, 7)
    base_terms = _toom4_tower12_raw_terms(sub_poly, coeffs, nz5)
    tmul = lambda a, b: _gf8_toom4_mul12(coeffs, a, b, sub_poly)

    r0 = 0
    for g_cand in range(8, 1 << m):
        val, gp = 0, 1
        for d in range(m + 1):
            if (poly >> d) & 1:
                val ^= gp
            gp = tmul(gp, g_cand)
        if val == 0:
            r0 = g_cand
            break
    if r0 == 0:
        return None

    best: tuple[int, list[tuple[int, int, int]]] | None = None
    root = r0
    for _ in range(m):
        phi_cols = []
        cur = 1
        for _ in range(m):
            phi_cols.append(cur)
            cur = tmul(cur, root)
        rows = [0] * m
        for r in range(m):
            for c_i in range(m):
                if (phi_cols[c_i] >> r) & 1:
                    rows[r] |= 1 << c_i
            rows[r] |= 1 << (m + r)
        invertible = True
        for col in range(m):
            piv = next((r for r in range(col, m) if (rows[r] >> col) & 1), -1)
            if piv < 0:
                invertible = False
                break
            rows[col], rows[piv] = rows[piv], rows[col]
            for r in range(m):
                if r != col and ((rows[r] >> col) & 1):
                    rows[r] ^= rows[col]
        if invertible:
            phi_inv_cols = []
            for c_i in range(m):
                cv = 0
                for r in range(m):
                    if (rows[r] >> (m + c_i)) & 1:
                        cv |= 1 << r
                phi_inv_cols.append(cv)
            terms: list[tuple[int, int, int]] = []
            pop = 0
            for am_t, bm_t, cm_t in base_terms:
                am_p = bm_p = cm_p = 0
                for i in range(m):
                    if (am_t & phi_cols[i]).bit_count() & 1:
                        am_p |= 1 << i
                    if (bm_t & phi_cols[i]).bit_count() & 1:
                        bm_p |= 1 << i
                    if (cm_t >> i) & 1:
                        cm_p ^= phi_inv_cols[i]
                pop += am_p.bit_count() + bm_p.bit_count() + cm_p.bit_count()
                terms.append((am_p, bm_p, cm_p))
            if best is None or pop < best[0]:
                best = (pop, terms)
        root = tmul(root, root)
    return best[1] if best is not None else None


@lru_cache(maxsize=None)
def _field_mul_terms(m: int, poly: int) -> tuple[tuple[int, int, int], ...]:
    """Return lowest-CCX zero-ancilla bilinear `(a_mask, b_mask, c_mask)` terms for GF(2^m)."""
    if m == 12:
        toom4 = _toom4_quartic_terms(m, poly)
        if toom4 is not None:
            return tuple(toom4)
    if m in (6, 12):
        toom = _toom3_cubic_terms(m, poly)
        if toom is not None:
            return tuple(toom)
    return tuple((am, bm, _reduce_deg_mask(dm, poly, m)) for am, bm, dm in _karatsuba_terms(m))


def _bits_of(mask: int) -> list[int]:
    out = []
    i = 0
    while mask:
        if mask & 1:
            out.append(i)
        mask >>= 1
        i += 1
    return out


def emit_bilinear_xor(
    ops: list[cirq.Operation],
    a_qubits: list[cirq.Qid],
    b_qubits: list[cirq.Qid],
    c_qubits: list[cirq.Qid],
    a_mask: int,
    b_mask: int,
    c_mask: int,
) -> None:
    """Emit c[S] ^= (xor a[A]) & (xor b[B]) with EXACTLY 1 CCX and 0 ancillas."""
    if a_mask == 0 or b_mask == 0 or c_mask == 0:
        return
    as_ = _bits_of(a_mask)
    bs_ = _bits_of(b_mask)
    cs_ = _bits_of(c_mask)
    pa, pb, pc = as_[0], bs_[0], cs_[0]
    for i in as_[1:]:
        ops.append(cirq.CNOT(a_qubits[i], a_qubits[pa]))
    for j in bs_[1:]:
        ops.append(cirq.CNOT(b_qubits[j], b_qubits[pb]))
    for k in cs_[1:]:
        ops.append(cirq.CNOT(c_qubits[pc], c_qubits[k]))
    ops.append(cirq.CCX(a_qubits[pa], b_qubits[pb], c_qubits[pc]))
    for k in cs_[1:]:
        ops.append(cirq.CNOT(c_qubits[pc], c_qubits[k]))
    for j in reversed(bs_[1:]):
        ops.append(cirq.CNOT(b_qubits[j], b_qubits[pb]))
    for i in reversed(as_[1:]):
        ops.append(cirq.CNOT(a_qubits[i], a_qubits[pa]))


def _order_bilinear_terms(terms: list[tuple[int, int, int]]) -> tuple[tuple[int, int, int], ...]:
    """Greedy Hamming-nearest ordering over `(cm, am, bm)` maximizing adjacent CNOT cancellation."""
    if not terms:
        return ()
    rem = sorted(terms, key=lambda t: (t[2], t[0], t[1]))
    ordered = [rem.pop(0)]
    while rem:
        pa, pb, pc = ordered[-1]
        best_i = min(
            range(len(rem)),
            key=lambda i: (
                0 if rem[i][2] == pc else 1,
                2 * (rem[i][2] ^ pc).bit_count()
                + (rem[i][0] ^ pa).bit_count()
                + (rem[i][1] ^ pb).bit_count(),
                rem[i][2],
                rem[i][0],
                rem[i][1],
            ),
        )
        ordered.append(rem.pop(best_i))
    return tuple(ordered)


@lru_cache(maxsize=None)
def _compiled_bilinear_plan(
    m: int, ordered_terms: tuple[tuple[int, int, int], ...], compress: bool
) -> tuple[tuple[int, int, int, int], ...]:
    """Build (and optionally CNOT-compress) integer gate opcodes `(is_ccx, q0, q1, q2)` on `0..3m-1`."""
    qs = cirq.LineQubit.range(3 * m)
    a_q, b_q, c_q = qs[:m], qs[m : 2 * m], qs[2 * m : 3 * m]
    raw_ops: list[cirq.Operation] = []
    for am, bm, cm in ordered_terms:
        emit_bilinear_xor(raw_ops, a_q, b_q, c_q, am, bm, cm)
    seq = compress_cnot_circuit(cirq.Circuit(raw_ops)).all_operations() if compress else raw_ops
    plan: list[tuple[int, int, int, int]] = []
    for op in seq:
        if op.gate == cirq.CCX:
            q0, q1, q2 = op.qubits
            plan.append((1, q0.x, q1.x, q2.x))
        else:
            q0, q1 = op.qubits
            plan.append((0, q0.x, q1.x, 0))
    return tuple(plan)


def _emit_bilinear_plan(
    ops: list[cirq.Operation],
    a_q: list[cirq.Qid],
    b_q: list[cirq.Qid],
    c_q: list[cirq.Qid],
    m: int,
    raw_terms: list[tuple[int, int, int]],
    compress: bool,
) -> None:
    """Emit ordered (and optionally CNOT-compressed) bilinear product-accumulate terms."""
    ordered = (
        _order_bilinear_terms(raw_terms)
        if (compress and len(raw_terms) > 3)
        else tuple(sorted(raw_terms, key=lambda t: (t[0], t[1])))
    )
    plan = _compiled_bilinear_plan(m, ordered, compress)
    all_q = list(a_q) + list(b_q) + list(c_q)
    for is_ccx, i0, i1, i2 in plan:
        if is_ccx:
            ops.append(cirq.CCX(all_q[i0], all_q[i1], all_q[i2]))
        else:
            ops.append(cirq.CNOT(all_q[i0], all_q[i1]))


def emit_gf_mul_xor(
    ops: list[cirq.Operation],
    a_q: list[cirq.Qid],
    b_q: list[cirq.Qid],
    c_q: list[cirq.Qid],
    m: int,
    poly: int,
    compress: bool = True,
) -> None:
    """Append in-place reversible zero-ancilla field multiply-accumulate: c ^= a * b."""
    _emit_bilinear_plan(ops, a_q, b_q, c_q, m, list(_field_mul_terms(m, poly)), compress)


def emit_gf_mul_linear_a_xor(
    ops: list[cirq.Operation],
    a_q: list[cirq.Qid],
    b_q: list[cirq.Qid],
    c_q: list[cirq.Qid],
    a_lin_cols: list[int],
    b_lin_cols: list[int],
    m: int,
    poly: int,
    compress: bool = True,
) -> None:
    """Append c ^= (L_A a) * (L_B b) in-place with ZERO extra qubits (fuses linear maps into masks!)."""
    def pullback(mask: int, cols: list[int]) -> int:
        out = 0
        for i, col in enumerate(cols):
            if (mask & col).bit_count() & 1:
                out |= 1 << i
        return out

    terms = [
        (pullback(am, a_lin_cols), pullback(bm, b_lin_cols), cm)
        for am, bm, cm in _field_mul_terms(m, poly)
    ]
    _emit_bilinear_plan(ops, a_q, b_q, c_q, m, terms, compress)


def emit_gf_self_mul_anf_xor(
    ops: list[cirq.Operation],
    x_q: list[cirq.Qid],
    c_q: list[cirq.Qid],
    a_lin_cols: list[int],
    b_lin_cols: list[int],
    k: int,
    poly: int,
) -> None:
    """Append c ^= (L_A x) * (L_B x) via exact degree-2 GF(2) ANF (<= k*(k-1)/2 CCX, 0 ancillas!).

    Because x_i^2 = x_i in GF(2), diagonal terms collapse to pure CNOTs (0 CCX), avoiding
    qubit aliasing AND strictly beating Karatsuba for k=3 (<=3 vs 6) and k=4 (<=6 vs 9).
    """
    lin = [0] * k
    quad: dict[tuple[int, int], int] = {}
    for i in range(k):
        for j in range(k):
            prod = gf2c.gf_mul_karatsuba(a_lin_cols[i], b_lin_cols[j], k, poly)
            if prod == 0:
                continue
            if i == j:
                lin[i] ^= prod
            else:
                pair = (i, j) if i < j else (j, i)
                quad[pair] = quad.get(pair, 0) ^ prod
    for i, mask in enumerate(lin):
        for r in _bits_of(mask):
            ops.append(cirq.CNOT(x_q[i], c_q[r]))
    for (i, j), mask in sorted(quad.items()):
        if mask == 0:
            continue
        cs_ = _bits_of(mask)
        pc = cs_[0]
        for r in cs_[1:]:
            ops.append(cirq.CNOT(c_q[pc], c_q[r]))
        ops.append(cirq.CCX(x_q[i], x_q[j], c_q[pc]))
        for r in cs_[1:]:
            ops.append(cirq.CNOT(c_q[pc], c_q[r]))


def emit_linear_inplace_cnot(
    ops: list[cirq.Operation], qubits: list[cirq.Qid], cols: list[int]
) -> None:
    """Synthesize invertible GF(2) linear map x -> M x in-place via Gauss-Jordan CNOTs (0 CCX)."""
    m = len(qubits)
    # Build row bitmasks of M; reduce M -> I using row ops, then replay inverse row ops.
    rows = [0] * m
    for r in range(m):
        for c in range(m):
            if (cols[c] >> r) & 1:
                rows[r] |= 1 << c
    fwd_ops: list[tuple[int, int]] = []  # (ctrl, targ)
    for col in range(m):
        piv = next((r for r in range(col, m) if (rows[r] >> col) & 1), None)
        if piv is None:
            raise ValueError("Singular GF(2) matrix")
        if piv != col:
            rows[col], rows[piv] = rows[piv], rows[col]
            fwd_ops.extend([(col, piv), (piv, col), (col, piv)])
        for r in range(m):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
                fwd_ops.append((col, r))
    # Inverting the reduction sequence maps I -> M.
    for ctrl, targ in reversed(fwd_ops):
        ops.append(cirq.CNOT(qubits[ctrl], qubits[targ]))


def emit_linear_xor(
    ops: list[cirq.Operation], src: list[cirq.Qid], dst: list[cirq.Qid], cols: list[int]
) -> None:
    """Append dst ^= M * src using pure CNOTs (0 CCX)."""
    for i, col in enumerate(cols):
        for r in _bits_of(col):
            ops.append(cirq.CNOT(src[i], dst[r]))


def _ops_commute_classical(op1: cirq.Operation, op2: cirq.Operation) -> bool:
    """Sufficient sound commutation test for {X, CNOT, CCX} gates."""
    q1, q2 = op1.qubits, op2.qubits
    if not (set(q1) & set(q2)):
        return True
    # Controls only read; target only writes (XOR). Two classical gates commute iff
    # neither gate's target is a control of the other!
    c1, t1 = set(q1[:-1]), q1[-1]
    c2, t2 = set(q2[:-1]), q2[-1]
    return (t1 not in c2) and (t2 not in c1)


def compress_cnot_circuit(circuit: cirq.Circuit, max_window: int = 256) -> cirq.Circuit:
    """Cancel inverse CNOT/X/CCX pairs separated only by commuting gates (O(L * max_window))."""
    buf: list[cirq.Operation] = []
    for op in circuit.all_operations():
        cancelled = False
        stop = max(-1, len(buf) - 1 - max_window)
        for i in range(len(buf) - 1, stop, -1):
            prev = buf[i]
            if prev.gate == op.gate and prev.qubits == op.qubits and op.gate in (cirq.CNOT, cirq.X, cirq.CCX):
                buf.pop(i)
                cancelled = True
                break
            if not _ops_commute_classical(prev, op):
                break
        if not cancelled:
            buf.append(op)
    return cirq.Circuit(buf)


def build_karatsuba_mul_circuit(
    m: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build exact zero-ancilla |a>|b>|c> -> |a>|b>|c ^ (a*b)> Cirq circuit."""
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    a_q = cirq.LineQubit.range(0, m)
    b_q = cirq.LineQubit.range(m, 2 * m)
    c_q = cirq.LineQubit.range(2 * m, 3 * m)
    ops: list[cirq.Operation] = []
    emit_gf_mul_xor(ops, a_q, b_q, c_q, m, p, compress=compress)
    circ = cirq.Circuit(ops)
    return circ, {"a": a_q, "b": b_q, "c": c_q, "anc": []}


def build_tower_inv_circuit(
    m: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build cleanly uncomputed |a>|out>|0_anc> -> |a>|out ^ a^-1>|0_anc> Cirq circuit.

    Supports even m in {4, 6, 8} via CompositeFieldTower GF((2^k)^2).
    Handles a = 0 deterministically by outputting 0 (standard reversible convention).
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    tower = gf2c.CompositeFieldTower(m, p)
    k = tower.k
    sp = tower.sub_poly

    id_cols = [1 << i for i in range(k)]
    sq_cols = [gf2c._gf_square_linear(1 << i, k, sp) for i in range(k)]
    sq2_cols = [gf2c._gf_square_linear(c, k, sp) for c in sq_cols]
    nu_sq_cols = [gf2c.gf_mul_karatsuba(tower.nu, c, k, sp) for c in sq_cols]

    a_q = cirq.LineQubit.range(0, m)
    out_q = cirq.LineQubit.range(m, 2 * m)
    anc_start = 2 * m
    norm_q = cirq.LineQubit.range(anc_start, anc_start + k)
    if k == 2:
        anc_q = list(norm_q)
        ninv_q = norm_q  # For GF(4), norm^-1 = norm^2 (pure linear!)
        t_q = []
    elif k == 3:
        ninv_q = cirq.LineQubit.range(anc_start + k, anc_start + 2 * k)
        anc_q = list(norm_q) + list(ninv_q)
        t_q = []
    elif k == 4:
        t_q = cirq.LineQubit.range(anc_start + k, anc_start + 2 * k)
        ninv_q = cirq.LineQubit.range(anc_start + 2 * k, anc_start + 3 * k)
        anc_q = list(norm_q) + list(t_q) + list(ninv_q)
    else:
        raise ValueError(f"Unsupported m={m}")

    a0, a1 = a_q[:k], a_q[k:]
    o0, o1 = out_q[:k], out_q[k:]

    ops: list[cirq.Operation] = []
    # 1. Transform input into tower basis in-place (pure CNOTs, restored at end).
    emit_linear_inplace_cnot(ops, a_q, tower.fwd_cols)

    # 2. Compute norm + norm_inv into ancillas (record to cleanly uncompute!).
    comp_ops: list[cirq.Operation] = []
    emit_linear_xor(comp_ops, a0, norm_q, sq_cols)
    emit_linear_xor(comp_ops, a1, norm_q, nu_sq_cols)
    emit_gf_mul_xor(comp_ops, a0, a1, norm_q, k, sp, compress=compress)
    if k == 3:
        # norm^6 = norm^2 * norm^4 via exact degree-2 ANF (<= 3 CCX instead of 6!).
        emit_gf_self_mul_anf_xor(comp_ops, norm_q, ninv_q, sq_cols, sq2_cols, k, sp)
    elif k == 4:
        # t = norm * norm^2 via exact degree-2 ANF (<= 6 CCX instead of 9!); ninv = t^4 * norm^2 (9 CCX).
        emit_gf_self_mul_anf_xor(comp_ops, norm_q, t_q, id_cols, sq_cols, k, sp)
        emit_gf_mul_linear_a_xor(
            comp_ops, t_q, norm_q, ninv_q, sq2_cols, sq_cols, k, sp, compress=compress
        )

    ops.extend(comp_ops)

    # 3. Transform output into tower basis (or pre-conjugate so out ^= inv_cols * tower_out).
    emit_linear_inplace_cnot(ops, out_q, tower.fwd_cols)
    ninv_cols = sq_cols if k == 2 else id_cols
    # o1 ^= ninv * a1
    emit_gf_mul_linear_a_xor(ops, ninv_q, a1, o1, ninv_cols, id_cols, k, sp, compress=compress)
    # Temporarily form a0' = a0 ^ a1 in-place, multiply into o0, restore a0.
    for i in range(k):
        ops.append(cirq.CNOT(a1[i], a0[i]))
    emit_gf_mul_linear_a_xor(ops, ninv_q, a0, o0, ninv_cols, id_cols, k, sp, compress=compress)
    for i in range(k):
        ops.append(cirq.CNOT(a1[i], a0[i]))
    emit_linear_inplace_cnot(ops, out_q, tower.inv_cols)

    # 4. Uncompute ONLY the ancilla subcircuit (NOT the output muls!).
    ops.extend(reversed(comp_ops))

    # 5. Restore input register back to canonical polynomial basis.
    emit_linear_inplace_cnot(ops, a_q, tower.inv_cols)

    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"a": a_q, "out": out_q, "anc": anc_q}


def build_rs_syndrome_circuit(
    m: int, t: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build exact pure-CNOT (ZERO CCX!) RS narrow-sense syndrome circuit.

    Computes S_j ^= sum_{i=0}^{n-1} r_i * alpha^(i*(j+1)) for j = 0..2t-1, n = 2^m - 1.
    Every constant field multiplication over GF(2^m) is purely linear over GF(2)!
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, p)
    n = gf.size - 1
    rx_q = [cirq.LineQubit.range(i * m, (i + 1) * m) for i in range(n)]
    base = n * m
    synd_q = [cirq.LineQubit.range(base + j * m, base + (j + 1) * m) for j in range(2 * t)]
    ops: list[cirq.Operation] = []
    alpha = 2
    for j in range(2 * t):
        for i in range(n):
            c = gf.pow(alpha, (i * (j + 1)) % n)
            cols = [gf.mul(c, 1 << b) for b in range(m)]
            emit_linear_xor(ops, rx_q[i], synd_q[j], cols)
    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"rx": rx_q, "synd": synd_q, "anc": []}


def build_rs_omega_circuit(
    m: int, t: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build exact ZERO-ancilla reversible error-evaluator circuit Omega(x) ^= S(x)*sigma(x) mod x^t.

    Uses t*(t+1)//2 zero-ancilla Karatsuba multiply-accumulates (NO 2x uncompute factor!).
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    synd_q = [cirq.LineQubit.range(j * m, (j + 1) * m) for j in range(t)]
    off1 = t * m
    sigma_q = [cirq.LineQubit.range(off1 + i * m, off1 + (i + 1) * m) for i in range(t)]
    off2 = 2 * t * m
    omega_q = [cirq.LineQubit.range(off2 + k * m, off2 + (k + 1) * m) for k in range(t)]
    ops: list[cirq.Operation] = []
    for i in range(t):
        for j in range(t - i):
            emit_gf_mul_xor(ops, sigma_q[i], synd_q[j], omega_q[i + j], m, p)
    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"synd": synd_q, "sigma": sigma_q, "omega": omega_q, "anc": []}


def _emit_zero_test_xor(
    ops: list[cirq.Operation],
    val_q: list[cirq.Qid],
    out_q: cirq.Qid,
    scratch_q: list[cirq.Qid],
) -> None:
    """Emit out_q ^= (val_q == 0) using 2*(m-2)+1 CCX with m-2 cleanly restored ancillas."""
    m = len(val_q)
    for q in val_q:
        ops.append(cirq.X(q))
    if m == 1:
        ops.append(cirq.CNOT(val_q[0], out_q))
    elif m == 2:
        ops.append(cirq.CCX(val_q[0], val_q[1], out_q))
    else:
        assert len(scratch_q) >= m - 2
        ladder: list[cirq.Operation] = [cirq.CCX(val_q[0], val_q[1], scratch_q[0])]
        for i in range(2, m - 1):
            ladder.append(cirq.CCX(scratch_q[i - 2], val_q[i], scratch_q[i - 1]))
        ops.extend(ladder)
        ops.append(cirq.CCX(scratch_q[m - 3], val_q[m - 1], out_q))
        ops.extend(reversed(ladder))
    for q in val_q:
        ops.append(cirq.X(q))


def _emit_zero_test_pair(
    ops: list[cirq.Operation],
    val_q: list[cirq.Qid],
    out_q: cirq.Qid,
    scratch_q: list[cirq.Qid],
    emit_body: Callable[[], None],
) -> None:
    """Toggle out_q ^= (val_q == 0), run `emit_body()`, then un-toggle while holding scratch_q.

    Avoids redundant middle uncompute/recompute of the (m-2)-CCX ladder when `emit_body()`
    does not mutate `val_q` or `scratch_q`, cutting zero-test CCX nearly in half (2*(m-1) vs 2*(2m-3)).
    """
    m = len(val_q)
    for q in val_q:
        ops.append(cirq.X(q))
    if m == 1:
        ops.append(cirq.CNOT(val_q[0], out_q))
        emit_body()
        ops.append(cirq.CNOT(val_q[0], out_q))
    elif m == 2:
        ops.append(cirq.CCX(val_q[0], val_q[1], out_q))
        emit_body()
        ops.append(cirq.CCX(val_q[0], val_q[1], out_q))
    else:
        assert len(scratch_q) >= m - 2
        ladder: list[cirq.Operation] = [cirq.CCX(val_q[0], val_q[1], scratch_q[0])]
        for i in range(2, m - 1):
            ladder.append(cirq.CCX(scratch_q[i - 2], val_q[i], scratch_q[i - 1]))
        ops.extend(ladder)
        ops.append(cirq.CCX(scratch_q[m - 3], val_q[m - 1], out_q))
        emit_body()
        ops.append(cirq.CCX(scratch_q[m - 3], val_q[m - 1], out_q))
        ops.extend(reversed(ladder))
    for q in val_q:
        ops.append(cirq.X(q))


def _const_mul_rows_from_fn(m: int, mul_fn: Callable[[int, int], int], val: int) -> list[int]:
    """Return bitmask rows `[row_0, ..., row_{m-1}]` for `x -> mul_fn(val, x)`."""
    rows = [0] * m
    for c in range(m):
        img = mul_fn(val, 1 << c)
        for r in range(m):
            if (img >> r) & 1:
                rows[r] |= 1 << c
    return rows


def _gf_const_mul_rows(m: int, poly: int, val: int) -> list[int]:
    """Return bitmask rows `[row_0, ..., row_{m-1}]` for `x -> val * x` over `GF(2^m)`."""
    return _const_mul_rows_from_fn(m, rs.GF2m(m, poly).mul, val)


def _synth_reduce_to_perm(m: int, rows_in: list[int]) -> tuple[list[tuple[int, int]], list[int]]:
    """Find row-XOR ops reducing invertible bitmask matrix `rows_in` to a permutation matrix `P`."""
    rows = list(rows_in)
    ops_rev: list[tuple[int, int]] = []
    # Phase 1: greedy weight-reducing row additions (`wt(d ^ r) < wt(d)`).
    while True:
        best_gain = 0
        best_pair: tuple[int, int] | None = None
        wts = [rw.bit_count() for rw in rows]
        for d in range(m):
            wd = wts[d]
            if wd <= 1:
                continue
            rd = rows[d]
            for r in range(m):
                if r == d:
                    continue
                gain = wd - (rd ^ rows[r]).bit_count()
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (r, d)
        if best_pair is None:
            break
        r, d = best_pair
        rows[d] ^= rows[r]
        ops_rev.append((r, d))

    # Phase 2: fill-in-minimizing Gaussian elimination + back-substitution to permutation `P`.
    used = [False] * m
    used_cols = [False] * m
    piv_seq: list[tuple[int, int]] = []
    for _ in range(m):
        best: tuple[int, int, int, int, int] | None = None
        for r in range(m):
            if used[r]:
                continue
            r_wt = rows[r].bit_count()
            for c in range(m):
                if used_cols[c] or not ((rows[r] >> c) & 1):
                    continue
                others = [d for d in range(m) if not used[d] and d != r and ((rows[d] >> c) & 1)]
                fill = sum((rows[d] ^ rows[r]).bit_count() - rows[d].bit_count() for d in others)
                cand = (len(others) + fill, len(others), r_wt, r, c)
                if best is None or cand < best:
                    best = cand
        assert best is not None
        _, _, _, r_piv, c_piv = best
        used[r_piv] = True
        used_cols[c_piv] = True
        piv_seq.append((r_piv, c_piv))
        for d in range(m):
            if not used[d] and ((rows[d] >> c_piv) & 1):
                rows[d] ^= rows[r_piv]
                ops_rev.append((r_piv, d))

    for idx in range(m - 1, -1, -1):
        r_piv, c_piv = piv_seq[idx]
        for prev_i in range(idx):
            r_prev, _ = piv_seq[prev_i]
            if (rows[r_prev] >> c_piv) & 1:
                rows[r_prev] ^= rows[r_piv]
                ops_rev.append((r_piv, r_prev))

    perm = [-1] * m
    for r_piv, c_piv in piv_seq:
        perm[r_piv] = c_piv
    return ops_rev, perm


def _transpose_bit_rows(m: int, rows: list[int]) -> list[int]:
    """Return bitmask rows of the `m x m` GF(2) matrix transpose."""
    return [sum(((rows[r] >> c) & 1) << r for r in range(m)) for c in range(m)]


def _synth_const_mul_plan(
    m: int,
    mul_fn: Callable[[int, int], int],
    val: int,
    val_inv: int,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Synthesize minimum-CNOT plan across 4-way `(M, M^-1, M^T, (M^-1)^T)` PLU-perm symmetries."""
    def inv_perm(p: list[int]) -> tuple[int, ...]:
        inv = [0] * m
        for r_i, c_i in enumerate(p):
            inv[c_i] = r_i
        return tuple(inv)

    rows_fwd = _const_mul_rows_from_fn(m, mul_fn, val)
    rows_inv = _const_mul_rows_from_fn(m, mul_fn, val_inv)

    o1_rev, p1 = _synth_reduce_to_perm(m, rows_fwd)
    o2_rev, p2 = _synth_reduce_to_perm(m, rows_inv)
    o3_rev, p3 = _synth_reduce_to_perm(m, _transpose_bit_rows(m, rows_fwd))
    o4_rev, p4 = _synth_reduce_to_perm(m, _transpose_bit_rows(m, rows_inv))

    cands = (
        (tuple((p1[c], p1[d]) for c, d in reversed(o1_rev)), tuple(p1)),
        (tuple(o2_rev), inv_perm(p2)),
        (tuple((d, c) for c, d in o3_rev), inv_perm(p3)),
        (tuple((p4[d], p4[c]) for c, d in reversed(o4_rev)), tuple(p4)),
    )
    return min(cands, key=lambda item: len(item[0]))


@lru_cache(maxsize=None)
def _compile_gf_alpha_inv_pow_plan(
    m: int, poly: int, power: int
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Compile minimum-CNOT `(cnots, perm)` realizing `wires <- alpha^-power * wires` (`0` anc).

    Compares `power` virtual `alpha^-1` shifts against direct & inverse GF(2) greedy+PLU
    synthesis modulo output wire permutation, selecting the strictly smallest CNOT count.
    """
    taps = _gf_alpha_inv_taps(m, poly)
    wires = list(range(m))
    virt_cnots: list[tuple[int, int]] = []
    for _ in range(power):
        for b in taps:
            virt_cnots.append((wires[0], wires[b]))
        wires = wires[1:] + wires[:1]
    best_ops = tuple(virt_cnots)
    best_perm = tuple(wires)

    if power * len(taps) > m - 1:
        gf = rs.GF2m(m, poly)
        val = gf.pow(gf.inv(2), power)
        val_inv = gf.pow(2, power)
        synth_ops, synth_perm = _synth_const_mul_plan(m, gf.mul, val, val_inv)
        if len(synth_ops) < len(best_ops):
            best_ops, best_perm = synth_ops, synth_perm

    return best_ops, best_perm


def _sub_inv_gf(a: int, sub_poly: int, sub_m: int) -> int:
    """Return multiplicative inverse of nonzero `a` in `GF(2^sub_m)[sub_poly]`."""
    for b in range(1, 1 << sub_m):
        if _gf_sub_mul(a, b, sub_poly, sub_m) == 1:
            return b
    raise ZeroDivisionError("Zero has no multiplicative inverse in GF(2^m)")


def _gf16_tower_mul12(c_irr: int, x: int, y: int, sub_poly: int = 0b10011) -> int:
    """Multiply two elements in `GF(2^4)^3 / (z^3 + c_irr)` over `GF(2^4)[sub_poly]`."""
    x0, x1, x2 = x & 15, (x >> 4) & 15, (x >> 8) & 15
    y0, y1, y2 = y & 15, (y >> 4) & 15, (y >> 8) & 15
    z0 = _gf_sub_mul(x0, y0, sub_poly, 4) ^ _gf_sub_mul(
        c_irr, _gf_sub_mul(x1, y2, sub_poly, 4) ^ _gf_sub_mul(x2, y1, sub_poly, 4), sub_poly, 4
    )
    z1 = (
        _gf_sub_mul(x0, y1, sub_poly, 4)
        ^ _gf_sub_mul(x1, y0, sub_poly, 4)
        ^ _gf_sub_mul(c_irr, _gf_sub_mul(x2, y2, sub_poly, 4), sub_poly, 4)
    )
    z2 = (
        _gf_sub_mul(x0, y2, sub_poly, 4)
        ^ _gf_sub_mul(x1, y1, sub_poly, 4)
        ^ _gf_sub_mul(x2, y0, sub_poly, 4)
    )
    return z0 | (z1 << 4) | (z2 << 8)


def _gf16_tower_pow12(c_irr: int, x: int, exp: int, sub_poly: int = 0b10011) -> int:
    """Binary exponentiation in `GF(2^4)^3 / (z^3 + c_irr)`."""
    res, base, e = 1, x, exp
    while e > 0:
        if e & 1:
            res = _gf16_tower_mul12(c_irr, res, base, sub_poly)
        e >>= 1
        if e > 0:
            base = _gf16_tower_mul12(c_irr, base, base, sub_poly)
    return res


@lru_cache(maxsize=None)
def _toom3_tower12_raw_terms(
    sub_poly: int = 0b10011, c_irr: int = 5, p2: int = 14, p3: int = 15
) -> tuple[tuple[int, int, int], ...]:
    """Return 45 bilinear AND terms directly in `GF(2^4)^3` Toom-3 basis (`480 CX`)."""
    sq = lambda v: _gf_sub_mul(v, v, sub_poly, 4)
    pts = [(1, 0, 0), (1, 1, 1), (1, p2, sq(p2)), (1, p3, sq(p3)), (0, 0, 1)]
    V = [
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [1, p2, sq(p2), _gf_sub_mul(p2, sq(p2), sub_poly, 4), sq(sq(p2))],
        [1, p3, sq(p3), _gf_sub_mul(p3, sq(p3), sub_poly, 4), sq(sq(p3))],
        [0, 0, 0, 0, 1],
    ]
    I = [[1 if i == j else 0 for j in range(5)] for i in range(5)]
    M = [V[i] + I[i] for i in range(5)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if M[r][col])
        M[col], M[piv] = M[piv], M[col]
        inv_p = _sub_inv_gf(M[col][col], sub_poly, 4)
        M[col] = [_gf_sub_mul(v, inv_p, sub_poly, 4) for v in M[col]]
        for r in range(5):
            if r != col and M[r][col]:
                fac = M[r][col]
                M[r] = [M[r][j] ^ _gf_sub_mul(fac, M[col][j], sub_poly, 4) for j in range(10)]
    inv_v = [row[5:] for row in M]

    sub_red = [[0] * 4 for _ in range(7)]
    for d in range(7):
        v = 1 << d
        for i in range(6, 3, -1):
            if (v >> i) & 1:
                v ^= sub_poly << (i - 4)
        for o in range(4):
            sub_red[d][o] = (v >> o) & 1

    k4 = _karatsuba_terms(4)
    terms: list[tuple[int, int, int]] = []
    for r in range(5):
        a0, a1, a2 = pts[r]
        row_masks = [0] * 4
        for o in range(4):
            for dg, ac in enumerate((a0, a1, a2)):
                if ac:
                    for i in range(4):
                        if (_gf_sub_mul(ac, 1 << i, sub_poly, 4) >> o) & 1:
                            row_masks[o] |= 1 << (4 * dg + i)
        for ka, kb, kd in k4:
            am = bm = 0
            for bit in range(4):
                if (ka >> bit) & 1:
                    am ^= row_masks[bit]
                if (kb >> bit) & 1:
                    bm ^= row_masks[bit]
            cm = 0
            for d_bit in range(7):
                if not ((kd >> d_bit) & 1):
                    continue
                for out_s in range(4):
                    if sub_red[d_bit][out_s]:
                        for deg in range(5):
                            coef = inv_v[deg][r]
                            if coef:
                                bd = deg if deg < 3 else deg - 3
                                mul_c = 1 if deg < 3 else c_irr
                                eff = _gf_sub_mul(coef, mul_c, sub_poly, 4)
                                cm ^= _gf_sub_mul(eff, 1 << out_s, sub_poly, 4) << (4 * bd)
            terms.append((am, bm, cm))
    return tuple(terms)


@dataclass(frozen=True)
class _Toom3Tower12Spec:
    """Optimal `GF(2^12)[poly] <-> GF(2^4)^3` Toom-3 isomorphism minimizing DQI CNOTs."""

    poly: int
    sub_poly: int
    c_irr: int
    g0: int
    g0_inv: int
    phi_cols: tuple[int, ...]
    phi_inv_cols: tuple[int, ...]
    sq_cols: tuple[int, ...]
    terms: tuple[tuple[int, int, int], ...]

    def tmul(self, a: int, b: int) -> int:
        return _gf16_tower_mul12(self.c_irr, a, b, self.sub_poly)

    def apply_phi(self, val: int) -> int:
        out = 0
        for c, col in enumerate(self.phi_cols):
            if (val >> c) & 1:
                out ^= col
        return out


@lru_cache(maxsize=None)
def _toom3_tower12_spec(poly: int) -> _Toom3Tower12Spec:
    """Construct `(sub_poly=0b10011, c_irr=5)` Toom-3 tower spec for any `GF(2^12)` poly."""
    sub_poly, c_irr = 0b10011, 5
    tmul = lambda a, b: _gf16_tower_mul12(c_irr, a, b, sub_poly)
    tpow = lambda a, e: _gf16_tower_pow12(c_irr, a, e, sub_poly)

    roots: list[int] = []
    for cand in range(16, 4096):
        val, acc = 1, 0
        for b in range(13):
            if (poly >> b) & 1:
                acc ^= val
            if b < 12:
                val = tmul(val, cand)
        if acc == 0:
            roots.append(cand)
            break
    if not roots:
        raise ValueError(f"Polynomial {hex(poly)} has no root in GF(16)^3[5]")
    r0 = roots[0]
    conj_roots = []
    cur = r0
    for _ in range(12):
        conj_roots.append(cur)
        cur = tmul(cur, cur)

    q12 = cirq.LineQubit.range(12)
    best: tuple[int, int, int, int, tuple[int, ...]] | None = None
    for g0 in conj_roots:
        cols = []
        v = 1
        for _ in range(12):
            cols.append(v)
            v = tmul(v, g0)
        p_ops: list[cirq.Operation] = []
        emit_linear_inplace_cnot(p_ops, q12, cols)
        g0_inv = tpow(g0, 4094)
        chien_cx = 0
        for j in range(1, 36):
            ops_j, _ = _synth_const_mul_plan(12, tmul, tpow(g0_inv, j), tpow(g0, j))
            chien_cx += len(ops_j)
        cand_key = (chien_cx, len(p_ops), g0, g0_inv, tuple(cols))
        if best is None or cand_key < best:
            best = cand_key

    assert best is not None
    _, _, best_g0, best_g0_inv, phi_cols = best
    phi_inv_cols = tuple(gf2c._invert_gf2_matrix(list(phi_cols), 12))
    sq_cols = tuple(tmul(1 << b, 1 << b) for b in range(12))
    return _Toom3Tower12Spec(
        poly=poly,
        sub_poly=sub_poly,
        c_irr=c_irr,
        g0=best_g0,
        g0_inv=best_g0_inv,
        phi_cols=phi_cols,
        phi_inv_cols=phi_inv_cols,
        sq_cols=sq_cols,
        terms=_toom3_tower12_raw_terms(sub_poly, c_irr, 14, 15),
    )


@lru_cache(maxsize=None)
def _compile_tower12_alpha_inv_pow_plan(
    poly: int, power: int
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Compile minimum-CNOT `(cnots, perm)` for `alpha^-power` inside Toom-3 tower basis."""
    spec = _toom3_tower12_spec(poly)
    tpow = lambda a, e: _gf16_tower_pow12(spec.c_irr, a, e, spec.sub_poly)
    return _synth_const_mul_plan(
        12, spec.tmul, tpow(spec.g0_inv, power), tpow(spec.g0, power)
    )


def emit_toom3_tower12_mul_xor(
    ops: list[cirq.Operation],
    a_q: list[cirq.Qid],
    b_q: list[cirq.Qid],
    c_q: list[cirq.Qid],
    compress: bool = True,
) -> None:
    """Append zero-ancilla `c ^= a * b` directly in `GF(2^4)^3` Toom-3 basis (`45 CCX, 480 CX`)."""
    _emit_bilinear_plan(ops, a_q, b_q, c_q, 12, list(_toom3_tower12_raw_terms()), compress)


def _gf8_toom4_mul12(
    coeffs: tuple[int, int, int, int], x: int, y: int, sub_poly: int = 0b1011
) -> int:
    """Multiply elements in `GF((2^3)^4)` over `y^4 + c3 y^3 + c2 y^2 + c1 y + c0`."""
    aa = [(x >> (3 * i)) & 7 for i in range(4)]
    bb = [(y >> (3 * i)) & 7 for i in range(4)]
    prod = [0] * 7
    for i in range(4):
        for j in range(4):
            prod[i + j] ^= _gf_sub_mul(aa[i], bb[j], sub_poly, 3)
    for deg in range(6, 3, -1):
        coef = prod[deg]
        if coef:
            prod[deg] = 0
            for k in range(4):
                if coeffs[k]:
                    prod[deg - 4 + k] ^= _gf_sub_mul(coef, coeffs[k], sub_poly, 3)
    return prod[0] | (prod[1] << 3) | (prod[2] << 6) | (prod[3] << 9)


def _gf8_toom4_pow12(
    coeffs: tuple[int, int, int, int], x: int, exp: int, sub_poly: int = 0b1011
) -> int:
    res, base = 1, x
    while exp:
        if exp & 1:
            res = _gf8_toom4_mul12(coeffs, res, base, sub_poly)
        base = _gf8_toom4_mul12(coeffs, base, base, sub_poly)
        exp >>= 1
    return res


@lru_cache(maxsize=None)
def _toom4_tower12_raw_terms(
    sub_poly: int = 0b1011,
    coeffs: tuple[int, int, int, int] = (6, 3, 0, 0),
    nz5: tuple[int, ...] = (1, 2, 5, 6, 7),
) -> tuple[tuple[int, int, int], ...]:
    """Return 42 bilinear AND terms in `GF(2^3)^4` Toom-4 basis (`602 CX`, `0` ancillas)."""
    sub_mul = lambda a, b: _gf_sub_mul(a, b, sub_poly, 3)
    xs = [0] + list(nz5)
    V = []
    for x in xs:
        row = [1]
        for _ in range(6):
            row.append(sub_mul(row[-1], x) if x else 0)
        V.append(row)
    V.append([0, 0, 0, 0, 0, 0, 1])  # inf -> coeff y^6
    M = [V[i] + [1 if i == j else 0 for j in range(7)] for i in range(7)]
    for col in range(7):
        piv = next(r for r in range(col, 7) if M[r][col])
        M[col], M[piv] = M[piv], M[col]
        inv_p = _sub_inv_gf(M[col][col], sub_poly, 3)
        M[col] = [sub_mul(v, inv_p) for v in M[col]]
        for r in range(7):
            if r != col and M[r][col]:
                fac = M[r][col]
                M[r] = [M[r][j] ^ sub_mul(fac, M[col][j]) for j in range(14)]
    inv_v = [row[7:] for row in M]

    red_poly: list[list[int]] = []
    for k in range(7):
        vec = [0] * 7
        vec[k] = 1
        for deg in range(6, 3, -1):
            if vec[deg]:
                c_deg = vec[deg]
                vec[deg] = 0
                for j in range(4):
                    if coeffs[j]:
                        vec[deg - 4 + j] ^= sub_mul(c_deg, coeffs[j])
        red_poly.append(vec[:4])

    sub_red = [[0] * 3 for _ in range(5)]
    for d in range(5):
        v = 1 << d
        for i in range(4, 2, -1):
            if (v >> i) & 1:
                v ^= sub_poly << (i - 3)
        for o in range(3):
            sub_red[d][o] = (v >> o) & 1

    pts_vals = []
    for x in xs:
        p = [1]
        for _ in range(3):
            p.append(sub_mul(p[-1], x) if x else 0)
        pts_vals.append(tuple(p))
    pts_vals.append((0, 0, 0, 1))

    k3 = _karatsuba_terms(3)
    terms: list[tuple[int, int, int]] = []
    for r in range(7):
        row_masks = [0] * 3
        for o in range(3):
            for dg, ac in enumerate(pts_vals[r]):
                if ac:
                    for i in range(3):
                        if (sub_mul(ac, 1 << i) >> o) & 1:
                            row_masks[o] |= 1 << (3 * dg + i)
        for ka, kb, kd in k3:
            am = bm = cm = 0
            for bit in range(3):
                if (ka >> bit) & 1:
                    am ^= row_masks[bit]
                if (kb >> bit) & 1:
                    bm ^= row_masks[bit]
            for d_bit in range(5):
                if not ((kd >> d_bit) & 1):
                    continue
                for out_s in range(3):
                    if sub_red[d_bit][out_s]:
                        for deg in range(7):
                            coef = inv_v[deg][r]
                            if coef:
                                for bd in range(4):
                                    rk = red_poly[deg][bd]
                                    if rk:
                                        eff = sub_mul(coef, rk)
                                        cm ^= sub_mul(eff, 1 << out_s) << (3 * bd)
            terms.append((am, bm, cm))
    return tuple(terms)


@dataclass(frozen=True)
class _Toom4Tower12Spec:
    """`GF(2^12)[poly] <-> GF(2^3)^4` Toom-4 isomorphism (`42 CCX, 0 anc`)."""

    poly: int
    sub_poly: int
    coeffs: tuple[int, int, int, int]
    g0: int
    g0_inv: int
    phi_cols: tuple[int, ...]
    phi_inv_cols: tuple[int, ...]
    sq_cols: tuple[int, ...]
    terms: tuple[tuple[int, int, int], ...]

    def tmul(self, a: int, b: int) -> int:
        return _gf8_toom4_mul12(self.coeffs, a, b, self.sub_poly)

    def apply_phi(self, val: int) -> int:
        out = 0
        for c, col in enumerate(self.phi_cols):
            if (val >> c) & 1:
                out ^= col
        return out


@lru_cache(maxsize=None)
def _toom4_tower12_spec(poly: int) -> _Toom4Tower12Spec:
    """Construct `(sub_poly=0b1011, coeffs=(6,3,0,0))` Toom-4 tower spec for any `GF(2^12)` poly."""
    sub_poly = 0b1011
    coeffs = (6, 3, 0, 0)
    tmul = lambda a, b: _gf8_toom4_mul12(coeffs, a, b, sub_poly)
    tpow = lambda a, e: _gf8_toom4_pow12(coeffs, a, e, sub_poly)

    r0 = 0
    for cand in range(8, 4096):
        val, acc = 1, 0
        for b in range(13):
            if (poly >> b) & 1:
                acc ^= val
            if b < 12:
                val = tmul(val, cand)
        if acc == 0:
            r0 = cand
            break
    if r0 == 0:
        raise ValueError(f"Polynomial {hex(poly)} has no root in GF(8)^4[y^4+u^2y+(u^2+u)]")

    conj_roots = []
    cur = r0
    for _ in range(12):
        conj_roots.append(cur)
        cur = tmul(cur, cur)

    q12 = cirq.LineQubit.range(12)
    best: tuple[int, int, int, int, tuple[int, ...], tuple[int, ...]] | None = None
    for g0 in conj_roots:
        cols = []
        v = 1
        for _ in range(12):
            cols.append(v)
            v = tmul(v, g0)
        p_ops: list[cirq.Operation] = []
        emit_linear_inplace_cnot(p_ops, q12, cols)
        inv_cols = gf2c._invert_gf2_matrix(cols, 12)
        pi_ops: list[cirq.Operation] = []
        emit_linear_inplace_cnot(pi_ops, q12, inv_cols)
        g0_inv = tpow(g0, 4094)
        cand_key = (len(p_ops) + len(pi_ops), len(p_ops), g0, g0_inv, tuple(cols), tuple(inv_cols))
        if best is None or cand_key < best:
            best = cand_key

    assert best is not None
    _, _, best_g0, best_g0_inv, phi_cols, phi_inv_cols = best
    sq_cols = tuple(tmul(1 << b, 1 << b) for b in range(12))
    return _Toom4Tower12Spec(
        poly=poly,
        sub_poly=sub_poly,
        coeffs=coeffs,
        g0=best_g0,
        g0_inv=best_g0_inv,
        phi_cols=phi_cols,
        phi_inv_cols=phi_inv_cols,
        sq_cols=sq_cols,
        terms=_toom4_tower12_raw_terms(sub_poly, coeffs, (1, 2, 5, 6, 7)),
    )


def emit_toom4_tower12_mul_xor(
    ops: list[cirq.Operation],
    a_q: list[cirq.Qid],
    b_q: list[cirq.Qid],
    c_q: list[cirq.Qid],
    compress: bool = True,
) -> None:
    """Append zero-ancilla `c ^= a * b` directly in `GF(2^3)^4` Toom-4 basis (`42 CCX, 602 CX`)."""
    _emit_bilinear_plan(ops, a_q, b_q, c_q, 12, list(_toom4_tower12_raw_terms()), compress)


def _gf_alpha_inv_taps(m: int, poly: int) -> list[int]:
    """Return interior parity-check bit indices for in-place *alpha^-1 mod poly."""
    assert (poly & 1) == 1, "Irreducible GF(2^m) polynomial must have constant term 1"
    return [b for b in range(1, m) if (poly >> b) & 1]


def _step_alpha_inv_virtual(
    ops: list[cirq.Operation], wires: list[cirq.Qid], taps: list[int]
) -> list[cirq.Qid]:
    """Multiply register in-place by alpha^-1 using <= wt(poly)-2 CNOTs + zero-gate wire rotation."""
    for b in taps:
        ops.append(cirq.CNOT(wires[0], wires[b]))
    return wires[1:] + wires[:1]


def _emit_wire_permutation(
    ops: list[cirq.Operation], cur_wires: list[cirq.Qid], target_wires: list[cirq.Qid]
) -> None:
    """Restore permuted register wires in-place to `target_wires` via disjoint 3-CNOT SWAPs."""
    cur = list(cur_wires)
    pos = {q: i for i, q in enumerate(cur)}
    for i, want in enumerate(target_wires):
        j = pos[want]
        if i != j:
            qi, qj = cur[i], cur[j]
            ops.append(cirq.CNOT(qi, qj))
            ops.append(cirq.CNOT(qj, qi))
            ops.append(cirq.CNOT(qi, qj))
            cur[i], cur[j] = cur[j], cur[i]
            pos[qi], pos[qj] = j, i


def build_rs_chien_circuit(
    m: int, t: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build exact reversible RS Chien-search circuit flagging hit[i] ^= (sigma(alpha^-i) == 0).

    Preloads sigma[0] into eval_q outside the loop and uses incremental virtual-permutation
    alpha^-j CNOT stepping (`len(taps)` CNOTs/step instead of full m x m matrix fanout).
    Total CCX = n * (2*m - 3) for m >= 2 (exact: 5*n for GF(16), 9*n for GF(64), 13*n for GF(256)).
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, p)
    n = gf.size - 1
    taps = _gf_alpha_inv_taps(m, p)
    sigma_q = [cirq.LineQubit.range(j * m, (j + 1) * m) for j in range(t + 1)]
    off = (t + 1) * m
    hit_q = cirq.LineQubit.range(off, off + n)
    eval_q = cirq.LineQubit.range(off + n, off + n + m)
    scratch_q = cirq.LineQubit.range(off + n + m, off + n + m + max(0, m - 2))

    ops: list[cirq.Operation] = [cirq.CNOT(sigma_q[0][b], eval_q[b]) for b in range(m)]
    sigma_cur = [list(sigma_q[j]) for j in range(1, t + 1)]
    for i in range(n):
        eval_ops: list[cirq.Operation] = [
            cirq.CNOT(reg[b], eval_q[b]) for reg in sigma_cur for b in range(m)
        ]
        ops.extend(eval_ops)
        _emit_zero_test_xor(ops, eval_q, hit_q[i], scratch_q)
        ops.extend(reversed(eval_ops))
        for j, reg in enumerate(sigma_cur, start=1):
            for _ in range(j):
                reg = _step_alpha_inv_virtual(ops, reg, taps)
            sigma_cur[j - 1] = reg
    for j, reg in enumerate(sigma_cur, start=1):
        _emit_wire_permutation(ops, reg, sigma_q[j])
    for b in range(m):
        ops.append(cirq.CNOT(sigma_q[0][b], eval_q[b]))

    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"sigma": sigma_q, "hit": hit_q, "anc": list(eval_q) + list(scratch_q)}


def _emit_tower_inv_fwd(
    ops: list[cirq.Operation],
    a_q: list[cirq.Qid],
    out_q: list[cirq.Qid],
    anc_q: list[cirq.Qid],
    tower: gf2c.CompositeFieldTower,
) -> None:
    """Forward tower inversion leaving intermediate subfield values in anc_q (for shared-block uncompute).

    Costs ONLY forward CCX (9 for GF(16), 21 for GF(64), 42 for GF(256)) instead of eager-clean
    (12 / 30 / 66), saving 6 / 18 / 48 CCX per position inside Forney when reversed as one block!
    """
    k = tower.k
    sp = tower.sub_poly
    id_cols = [1 << i for i in range(k)]
    sq_cols = [gf2c._gf_square_linear(1 << i, k, sp) for i in range(k)]
    sq2_cols = [gf2c._gf_square_linear(c, k, sp) for c in sq_cols]
    nu_sq_cols = [gf2c.gf_mul_karatsuba(tower.nu, c, k, sp) for c in sq_cols]

    norm_q = anc_q[:k]
    if k == 2:
        t_q, ninv_q = [], norm_q
    elif k == 3:
        t_q, ninv_q = [], anc_q[k : 2 * k]
    else:
        t_q, ninv_q = anc_q[k : 2 * k], anc_q[2 * k : 3 * k]

    a0, a1 = a_q[:k], a_q[k:]
    o0, o1 = out_q[:k], out_q[k:]
    emit_linear_inplace_cnot(ops, a_q, tower.fwd_cols)
    emit_linear_xor(ops, a0, norm_q, sq_cols)
    emit_linear_xor(ops, a1, norm_q, nu_sq_cols)
    emit_gf_mul_xor(ops, a0, a1, norm_q, k, sp)
    if k == 3:
        emit_gf_self_mul_anf_xor(ops, norm_q, ninv_q, sq_cols, sq2_cols, k, sp)
    elif k == 4:
        emit_gf_self_mul_anf_xor(ops, norm_q, t_q, id_cols, sq_cols, k, sp)
        emit_gf_mul_linear_a_xor(ops, t_q, norm_q, ninv_q, sq2_cols, sq_cols, k, sp)

    emit_linear_inplace_cnot(ops, out_q, tower.fwd_cols)
    ninv_cols = sq_cols if k == 2 else id_cols
    emit_gf_mul_linear_a_xor(ops, ninv_q, a1, o1, ninv_cols, id_cols, k, sp)
    for i in range(k):
        ops.append(cirq.CNOT(a1[i], a0[i]))
    emit_gf_mul_linear_a_xor(ops, ninv_q, a0, o0, ninv_cols, id_cols, k, sp)
    for i in range(k):
        ops.append(cirq.CNOT(a1[i], a0[i]))
    emit_linear_inplace_cnot(ops, out_q, tower.inv_cols)


def build_rs_forney_eval_circuit(
    m: int, t: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build exact reversible Stage 4 Forney error-correction circuit (rx[i] ^= hit[i] ? e_i : 0).

    Uses shared-ancilla Bennett block reversal (inv_fwd -> mag -> ctrl_xor -> mag^dag -> inv_fwd^dag),
    restoring ALL (4*m + inv_anc) workspace ancillas strictly to |0> after every position!
    Exact CCX per position: 2*(fwd_inv + mul) + m  ->  40 (GF(16)), 84 (GF(64)), 146 (GF(256)).
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, p)
    tower = gf2c.CompositeFieldTower(m, p)
    n = gf.size - 1
    inv_anc_n = {2: 2, 3: 6, 4: 12}[tower.k]

    omega_q = [cirq.LineQubit.range(j * m, (j + 1) * m) for j in range(t)]
    off = t * m
    sigma_q = [cirq.LineQubit.range(off + j * m, off + (j + 1) * m) for j in range(t + 1)]
    off += (t + 1) * m
    hit_q = cirq.LineQubit.range(off, off + n)
    off += n
    rx_q = [cirq.LineQubit.range(off + i * m, off + (i + 1) * m) for i in range(n)]
    off += n * m
    num_q = cirq.LineQubit.range(off, off + m)
    den_q = cirq.LineQubit.range(off + m, off + 2 * m)
    dinv_q = cirq.LineQubit.range(off + 2 * m, off + 3 * m)
    mag_q = cirq.LineQubit.range(off + 3 * m, off + 4 * m)
    ianc_q = cirq.LineQubit.range(off + 4 * m, off + 4 * m + inv_anc_n)
    all_anc = list(num_q) + list(den_q) + list(dinv_q) + list(mag_q) + list(ianc_q)

    taps = _gf_alpha_inv_taps(m, p)
    ops: list[cirq.Operation] = [cirq.CNOT(omega_q[0][b], num_q[b]) for b in range(m)]
    if t >= 2:
        ops.extend(cirq.CNOT(sigma_q[1][b], den_q[b]) for b in range(m))
    omega_cur = [list(omega_q[j]) for j in range(1, t)]
    odd_js = list(range(3, t + 1, 2))
    sigma_cur = [list(sigma_q[j]) for j in odd_js]

    for i in range(n):
        lin_in: list[cirq.Operation] = [
            cirq.CNOT(reg[b], num_q[b]) for reg in omega_cur for b in range(m)
        ] + [cirq.CNOT(reg[b], den_q[b]) for reg in sigma_cur for b in range(m)]

        inv_mul: list[cirq.Operation] = []
        _emit_tower_inv_fwd(inv_mul, den_q, dinv_q, ianc_q, tower)
        emit_gf_mul_xor(inv_mul, num_q, dinv_q, mag_q, m, p)

        ops.extend(lin_in)
        ops.extend(inv_mul)
        for b in range(m):
            ops.append(cirq.CCX(hit_q[i], mag_q[b], rx_q[i][b]))
        ops.extend(reversed(inv_mul))
        ops.extend(reversed(lin_in))

        for j, reg in enumerate(omega_cur, start=1):
            for _ in range(j):
                reg = _step_alpha_inv_virtual(ops, reg, taps)
            omega_cur[j - 1] = reg
        for idx, j in enumerate(odd_js):
            reg = sigma_cur[idx]
            for _ in range(j - 1):
                reg = _step_alpha_inv_virtual(ops, reg, taps)
            sigma_cur[idx] = reg

    for j, reg in enumerate(omega_cur, start=1):
        _emit_wire_permutation(ops, reg, omega_q[j])
    for idx, j in enumerate(odd_js):
        _emit_wire_permutation(ops, sigma_cur[idx], sigma_q[j])
    for b in range(m):
        ops.append(cirq.CNOT(omega_q[0][b], num_q[b]))
    if t >= 2:
        for b in range(m):
            ops.append(cirq.CNOT(sigma_q[1][b], den_q[b]))

    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"omega": omega_q, "sigma": sigma_q, "hit": hit_q, "rx": rx_q, "anc": all_anc}


def _emit_cond_inc(
    ops: list[cirq.Operation],
    hit: cirq.Qid,
    cnt_q: list[cirq.Qid],
    car_q: list[cirq.Qid],
) -> list[cirq.Operation]:
    """Emit reversible `cnt_q += hit` (mod 2^len(cnt_q)) returning emitted ops."""
    m_bits = len(cnt_q)
    em: list[cirq.Operation] = []
    if m_bits == 1:
        em.append(cirq.CNOT(hit, cnt_q[0]))
    elif m_bits == 2:
        em.append(cirq.CCX(hit, cnt_q[0], cnt_q[1]))
        em.append(cirq.CNOT(hit, cnt_q[0]))
    else:
        assert len(car_q) >= m_bits - 2
        em.append(cirq.CCX(hit, cnt_q[0], car_q[0]))
        for b in range(1, m_bits - 2):
            em.append(cirq.CCX(car_q[b - 1], cnt_q[b], car_q[b]))
        em.append(cirq.CCX(car_q[m_bits - 3], cnt_q[m_bits - 2], cnt_q[m_bits - 1]))
        for b in range(m_bits - 2, 0, -1):
            em.append(cirq.CNOT(car_q[b - 1], cnt_q[b]))
            prev = hit if b == 1 else car_q[b - 2]
            em.append(cirq.CCX(prev, cnt_q[b - 1], car_q[b - 1]))
        em.append(cirq.CNOT(hit, cnt_q[0]))
    ops.extend(em)
    return em


def _emit_slot_selectors(
    ops: list[cirq.Operation],
    hit: cirq.Qid,
    cnt_q: list[cirq.Qid],
    t: int,
    pool: list[cirq.Qid],
    assume_cnt_lt_t: bool = False,
) -> tuple[list[cirq.Qid], list[cirq.Operation]]:
    """Compute one-hot `sel[s] ^= hit & (cnt_q == s)` for s = 0..t-1.

    When `assume_cnt_lt_t=True`, callers guarantee `cnt_q < t` whenever `hit == 1`
    (and `hit == 0` when `cnt_q >= t`), which omits single-child `has_left`-only
    ancillas and achieves the exact `t - 1` Toffoli binary-demux bound.
    """
    nbits = len(cnt_q)
    em: list[cirq.Operation] = []
    pidx = 0
    cur: dict[int, cirq.Qid] = {0: hit}
    for b in range(nbits - 1, -1, -1):
        step = 1 << b
        nxt: dict[int, cirq.Qid] = {}
        for lo, w in cur.items():
            has_left = lo < t
            has_right = (lo + step) < t
            if has_left and has_right:
                wl = pool[pidx]
                wr = pool[pidx + 1]
                pidx += 2
                em.append(cirq.X(cnt_q[b]))
                em.append(cirq.CCX(w, cnt_q[b], wl))
                em.append(cirq.X(cnt_q[b]))
                em.append(cirq.CNOT(w, wr))
                em.append(cirq.CNOT(wl, wr))
                nxt[lo] = wl
                nxt[lo + step] = wr
            elif has_left:
                if assume_cnt_lt_t:
                    nxt[lo] = w
                else:
                    wl = pool[pidx]
                    pidx += 1
                    em.append(cirq.X(cnt_q[b]))
                    em.append(cirq.CCX(w, cnt_q[b], wl))
                    em.append(cirq.X(cnt_q[b]))
                    nxt[lo] = wl
        cur = nxt
    ops.extend(em)
    return [cur[s] for s in range(t)], em


def _emit_poly_horner_xor(
    ops: list[cirq.Operation],
    coeffs: list[list[cirq.Qid]],
    x_q: list[cirq.Qid],
    out_q: list[cirq.Qid],
    bufs: list[list[cirq.Qid]],
    m: int,
    poly: int,
    mul_fn: Callable[[list[cirq.Operation], list[cirq.Qid], list[cirq.Qid], list[cirq.Qid]], None]
    | None = None,
) -> None:
    """Emit out_q ^= sum_k coeffs[k] * x^k via Horner muls (bufs must have max(0, len-2) regs)."""
    d = len(coeffs)
    if d == 0:
        return
    if d == 1:
        for b in range(m):
            ops.append(cirq.CNOT(coeffs[0][b], out_q[b]))
        return
    assert len(bufs) >= d - 2
    cur = coeffs[d - 1]
    for step, k in enumerate(range(d - 2, -1, -1)):
        dst = out_q if k == 0 else bufs[step]
        if mul_fn is not None:
            mul_fn(ops, cur, x_q, dst)
        else:
            emit_gf_mul_xor(ops, cur, x_q, dst, m, poly)
        for b in range(m):
            ops.append(cirq.CNOT(coeffs[k][b], dst[b]))
        cur = dst


def build_rs_forney_compacted_circuit(
    m: int, t: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build compacted Stage 4 Forney circuit using ONLY 2*t tower inversions (instead of 2*n).

    Streams hit[0..n-1] into t root slots via binary counter + t-CCX tree mux (0-CCX constant
    CNOT root loading), runs Horner Omega & sigma' + tower_inv ONLY on the t packed slots,
    and cleanly uncomputes all ancillas while scattering error magnitudes back to rx[0..n-1].
    On RS(255,247,t=4), cuts Stage 4 CCX from 37,230 -> ~16,386 (2.27x!) with 8 vs 510 tower invs!
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, p)
    tower = gf2c.CompositeFieldTower(m, p)
    n = gf.size - 1
    inv_anc_n = {2: 2, 3: 6, 4: 12}[tower.k]
    cnt_bits = t.bit_length()

    omega_q = [cirq.LineQubit.range(j * m, (j + 1) * m) for j in range(t)]
    off = t * m
    sigma_q = [cirq.LineQubit.range(off + j * m, off + (j + 1) * m) for j in range(t + 1)]
    off += (t + 1) * m
    hit_q = cirq.LineQubit.range(off, off + n)
    off += n
    rx_q = [cirq.LineQubit.range(off + i * m, off + (i + 1) * m) for i in range(n)]
    off += n * m

    roots_q = [cirq.LineQubit.range(off + s * m, off + (s + 1) * m) for s in range(t)]
    off += t * m
    mags_q = [cirq.LineQubit.range(off + s * m, off + (s + 1) * m) for s in range(t)]
    off += t * m
    cnt_q = cirq.LineQubit.range(off, off + cnt_bits)
    off += cnt_bits

    odd_coeffs = [sigma_q[j] for j in range(1, t + 1, 2)]
    hbuf_n = max(0, t - 2)
    sbuf_n = max(0, len(odd_coeffs) - 2)
    need_x2 = 1 if len(odd_coeffs) >= 2 else 0
    num_q = cirq.LineQubit.range(off, off + m)
    den_q = cirq.LineQubit.range(off + m, off + 2 * m)
    dinv_q = cirq.LineQubit.range(off + 2 * m, off + 3 * m)
    off += 3 * m
    x2_q = cirq.LineQubit.range(off, off + m) if need_x2 else []
    off += m * need_x2
    hbuf_q = [cirq.LineQubit.range(off + j * m, off + (j + 1) * m) for j in range(hbuf_n)]
    off += hbuf_n * m
    sbuf_q = [cirq.LineQubit.range(off + j * m, off + (j + 1) * m) for j in range(sbuf_n)]
    off += sbuf_n * m
    ianc_q = cirq.LineQubit.range(off, off + inv_anc_n)

    # Disjoint-phase ancilla sharing: Pass 2/4 eval workspace returns strictly to |0>
    # outside Pass 2/4, so tree_pool (used only in Pass 1/3/5) aliases onto it with 0 extra gates!
    eval_pool = (
        list(num_q)
        + list(den_q)
        + list(dinv_q)
        + list(x2_q)
        + [q for reg in hbuf_q + sbuf_q for q in reg]
        + list(ianc_q)
    )
    tree_need = max(2, 2 * t)
    assert len(eval_pool) >= tree_need
    tree_pool = eval_pool[:tree_need]
    all_anc = (
        [q for reg in roots_q + mags_q + hbuf_q + sbuf_q for q in reg]
        + list(cnt_q)
        + list(num_q)
        + list(den_q)
        + list(dinv_q)
        + list(x2_q)
        + list(ianc_q)
    )

    sq_cols = [gf.mul(1 << b, 1 << b) for b in range(m)]
    alpha = 2
    ops: list[cirq.Operation] = []

    # Pass 1: Compact hit positions into roots_q[0..t-1] (0-CCX constant root write).
    pack_ops: list[cirq.Operation] = []
    pack_trace: list[tuple[list[cirq.Operation], list[cirq.Qid], list[cirq.Operation]]] = []
    for i in range(n):
        x_inv = gf.pow(alpha, n - i) if i > 0 else 1
        sel_q, sel_ops = _emit_slot_selectors(pack_ops, hit_q[i], cnt_q, t, tree_pool)
        for s in range(t):
            for b in range(m):
                if (x_inv >> b) & 1:
                    pack_ops.append(cirq.CNOT(sel_q[s], roots_q[s][b]))
        pack_ops.extend(reversed(sel_ops))
        inc_ops = _emit_cond_inc(pack_ops, hit_q[i], cnt_q, tree_pool) if i + 1 < n else []
        pack_trace.append((sel_ops, sel_q, inc_ops))
    ops.extend(pack_ops)

    # Pass 2: Evaluate Omega(roots[s]) / sigma'(roots[s]) -> mags[s] across ONLY t slots!
    eval_ops: list[cirq.Operation] = []
    for s in range(t):
        slot_fwd: list[cirq.Operation] = []
        _emit_poly_horner_xor(slot_fwd, omega_q, roots_q[s], num_q, hbuf_q, m, p)
        if need_x2:
            emit_linear_xor(slot_fwd, roots_q[s], x2_q, sq_cols)
            _emit_poly_horner_xor(slot_fwd, odd_coeffs, x2_q, den_q, sbuf_q, m, p)
        else:
            _emit_poly_horner_xor(slot_fwd, odd_coeffs, [], den_q, [], m, p)
        _emit_tower_inv_fwd(slot_fwd, den_q, dinv_q, ianc_q, tower)
        eval_ops.extend(slot_fwd)
        emit_gf_mul_xor(eval_ops, num_q, dinv_q, mags_q[s], m, p)
        eval_ops.extend(reversed(slot_fwd))
    ops.extend(eval_ops)

    # Pass 3: Scatter mags_q back to rx_q[i] while keeping roots_q alive for Pass 4 uncompute.
    for i in range(n - 1, -1, -1):
        sel_ops, sel_q, inc_ops = pack_trace[i]
        ops.extend(reversed(inc_ops))
        ops.extend(sel_ops)
        for s in range(t):
            for b in range(m):
                ops.append(cirq.CCX(sel_q[s], mags_q[s][b], rx_q[i][b]))
        ops.extend(reversed(sel_ops))

    # Pass 4: Uncompute mags_q cleanly using live roots_q; Pass 5 uncomputes roots_q (0->nu) then cnt_q (nu->0).
    ops.extend(reversed(eval_ops))
    ops.extend(pack_ops)
    for _, _, inc_ops in reversed(pack_trace):
        ops.extend(reversed(inc_ops))

    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"omega": omega_q, "sigma": sigma_q, "hit": hit_q, "rx": rx_q, "anc": all_anc}


def _emit_rs_t2_key_eq(
    ops: list[cirq.Operation],
    synd_q: list[list[cirq.Qid]],
    sigma1_q: list[cirq.Qid],
    sigma2_q: list[cirq.Qid],
    work_q: list[cirq.Qid],
    gf: rs.GF2m,
    tower: gf2c.CompositeFieldTower,
) -> None:
    """Emit closed-form Peterson-Gorenstein-Zierler t=2 key equation over GF(2^m) (char 2).

    Unified single-inversion formulation with ZERO CSWAPs covering 0, 1, and 2 errors:
      Delta = S0*S2 + S1^2,  z = (Delta == 0)
      D     = Delta ^ (z & S0)        (since Delta = 0 whenever z = 1)
      P1    = S0*S3 + S1*S2 ^ (z & S1) (since N1 = 0 for all nu <= 1!)
      N2    = S1*S3 + S2^2             (already 0 for all nu <= 1!)
      sigma1 ^= P1 * D^-1,   sigma2 ^= N2 * D^-1   (tower inv maps 0 -> 0).
    Requires 3*m + 1 + inv_anc_n clean ancillas in `work_q`; restores EVERY ancilla strictly
    to |0> on ALL 2^(4m) input states (including uncorrectable syndromes) via exact reversal.
    """
    m = gf.m
    p = gf.poly
    inv_anc_n = {2: 2, 3: 6, 4: 12}[tower.k]
    assert len(work_q) >= 3 * m + 1 + inv_anc_n
    sq_cols = [gf.mul(1 << b, 1 << b) for b in range(m)]
    s0, s1, s2, s3 = synd_q[0], synd_q[1], synd_q[2], synd_q[3]

    d_q = work_q[:m]
    dinv_q = work_q[m : 2 * m]
    buf_q = work_q[2 * m : 3 * m]
    z_q = work_q[3 * m]
    ianc_q = work_q[3 * m + 1 : 3 * m + 1 + inv_anc_n]

    # 1. Compute D, z, and D^-1 (reusing ianc_q[:m-2] as clean zero-test scratch).
    den_ops: list[cirq.Operation] = []
    emit_gf_mul_xor(den_ops, s0, s2, d_q, m, p)
    emit_linear_xor(den_ops, s1, d_q, sq_cols)
    _emit_zero_test_xor(den_ops, d_q, z_q, ianc_q[: max(0, m - 2)])
    for b in range(m):
        den_ops.append(cirq.CCX(z_q, s0[b], d_q[b]))
    _emit_tower_inv_fwd(den_ops, d_q, dinv_q, ianc_q, tower)
    ops.extend(den_ops)

    # 2. sigma1 ^= (S0*S3 + S1*S2 ^ (z & S1)) * D^-1, cleanly freeing buf_q immediately.
    p1_ops: list[cirq.Operation] = []
    emit_gf_mul_xor(p1_ops, s0, s3, buf_q, m, p)
    emit_gf_mul_xor(p1_ops, s1, s2, buf_q, m, p)
    for b in range(m):
        p1_ops.append(cirq.CCX(z_q, s1[b], buf_q[b]))
    ops.extend(p1_ops)
    emit_gf_mul_xor(ops, buf_q, dinv_q, sigma1_q, m, p)
    ops.extend(reversed(p1_ops))

    # 3. sigma2 ^= (S1*S3 + S2^2) * D^-1, cleanly freeing buf_q.
    n2_ops: list[cirq.Operation] = []
    emit_gf_mul_xor(n2_ops, s1, s3, buf_q, m, p)
    emit_linear_xor(n2_ops, s2, buf_q, sq_cols)
    ops.extend(n2_ops)
    emit_gf_mul_xor(ops, buf_q, dinv_q, sigma2_q, m, p)
    ops.extend(reversed(n2_ops))

    # 4. Uncompute D^-1, D, z.
    ops.extend(reversed(den_ops))


def build_rs_t2_key_eq_circuit(
    m: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build standalone clean reversible t=2 RS key-equation circuit over GF(2^m) (m in 4,6,8).

    Maps |synd[0..3], sigma[0..2], anc=0> -> |synd[0..3], sigma ^ [1, sigma1, sigma2], anc=0>.
    Exact raw CCX: 134 (GF(16), 15 anc), 264 (GF(64), 25 anc), 412 (GF(256), 37 anc).
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, p)
    tower = gf2c.CompositeFieldTower(m, p)
    inv_anc_n = {2: 2, 3: 6, 4: 12}[tower.k]

    synd_q = [cirq.LineQubit.range(j * m, (j + 1) * m) for j in range(4)]
    off = 4 * m
    sigma_q = [cirq.LineQubit.range(off + j * m, off + (j + 1) * m) for j in range(3)]
    off += 3 * m
    work_q = list(cirq.LineQubit.range(off, off + 3 * m + 1 + inv_anc_n))

    ops: list[cirq.Operation] = [cirq.X(sigma_q[0][0])]
    _emit_rs_t2_key_eq(ops, synd_q, sigma_q[1], sigma_q[2], work_q, gf, tower)
    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"synd": synd_q, "sigma": sigma_q, "anc": work_q}


def build_rs_t2_decoder_circuit(
    m: int, poly: int | None = None, compress: bool = True
) -> tuple[cirq.Circuit, dict]:
    """Build monolithic 100% pure-quantum reversible RS(2^m-1, 2^m-5, t=2) decoder (ZERO classical glue).

    Maps |rx, synd=0, anc=0> -> |cw, synd=S(e), anc=0> for all error weights nu <= 2, with EVERY
    internal ancilla (sigma1, sigma2, and shared workspace) strictly restored to |0>.
    Uses pre-divided affine Forney identity for char-2 t=2 (eliminating Omega(x) AND all n
    per-position field multiplications!), incremental virtual-permutation alpha^-1 CNOT stepping,
    and commuting zero-test ladder cancellation (`472 / 1,650 / 6,626 CCX` on RS(15/63/255)!):
      A0 = S0 * sigma1^-1,   A1 = S1 * sigma1^-1 ^ S0,   e_i = A0 ^ A1 * alpha^-i.
    """
    p = poly if poly is not None else rs.PRIM_POLYS[m]
    gf = rs.GF2m(m, p)
    tower = gf2c.CompositeFieldTower(m, p)
    n = gf.size - 1
    inv_anc_n = {2: 2, 3: 6, 4: 12}[tower.k]

    rx_q = [cirq.LineQubit.range(i * m, (i + 1) * m) for i in range(n)]
    off = n * m
    synd_q = [cirq.LineQubit.range(off + j * m, off + (j + 1) * m) for j in range(4)]
    off += 4 * m
    sigma1_q = list(cirq.LineQubit.range(off, off + m))
    sigma2_q = list(cirq.LineQubit.range(off + m, off + 2 * m))
    off += 2 * m
    scr_n = max(0, m - 2)
    work_n = 4 * m + 1 + scr_n + inv_anc_n
    work_q = list(cirq.LineQubit.range(off, off + work_n))
    all_anc = sigma1_q + sigma2_q + work_q

    ops: list[cirq.Operation] = []
    alpha = 2

    # Stage 1: Exact pure-CNOT syndrome extraction S_j ^= sum_i rx_i * alpha^(i*(j+1)) (0 CCX).
    for j in range(4):
        for i in range(n):
            c = gf.pow(alpha, (i * (j + 1)) % n)
            cols = [gf.mul(c, 1 << b) for b in range(m)]
            emit_linear_xor(ops, rx_q[i], synd_q[j], cols)

    # Stage 2: Closed-form single-inversion key equation (synd -> sigma1, sigma2; work stays |0>).
    keq_ops: list[cirq.Operation] = []
    _emit_rs_t2_key_eq(keq_ops, synd_q, sigma1_q, sigma2_q, work_q, gf, tower)
    ops.extend(keq_ops)

    # Stage 3+4: Fused Chien search + pre-divided affine Forney correction (e_i = A0 ^ A1*alpha^-i).
    a0_q = work_q[:m]
    a1_q = work_q[m : 2 * m]
    dinv_q = work_q[2 * m : 3 * m]
    eval_q = work_q[3 * m : 4 * m]
    hit_q = work_q[4 * m]
    scratch_q = work_q[4 * m + 1 : 4 * m + 1 + scr_n]
    ianc_q = work_q[4 * m + 1 + scr_n : 4 * m + 1 + scr_n + inv_anc_n]

    affine_ops: list[cirq.Operation] = []
    _emit_tower_inv_fwd(affine_ops, sigma1_q, dinv_q, ianc_q, tower)
    emit_linear_inplace_cnot(affine_ops, sigma1_q, tower.inv_cols)
    emit_gf_mul_xor(affine_ops, synd_q[0], dinv_q, a0_q, m, p)
    emit_gf_mul_xor(affine_ops, synd_q[1], dinv_q, a1_q, m, p)
    for b in range(m):
        affine_ops.append(cirq.CNOT(synd_q[0][b], a1_q[b]))
    ops.extend(affine_ops)

    taps = _gf_alpha_inv_taps(m, p)
    s1_cur, s2_cur, a1_cur = list(sigma1_q), list(sigma2_q), list(a1_q)
    ops.append(cirq.X(eval_q[0]))
    for i in range(n):
        eval_ops: list[cirq.Operation] = (
            [cirq.CNOT(s1_cur[b], eval_q[b]) for b in range(m)]
            + [cirq.CNOT(s2_cur[b], eval_q[b]) for b in range(m)]
        )
        ops.extend(eval_ops)

        def _correct_pos(pos: int = i, a1_w: list[cirq.Qid] = a1_cur) -> None:
            for b in range(m):
                ops.append(cirq.CNOT(a1_w[b], a0_q[b]))
            for b in range(m):
                ops.append(cirq.CCX(hit_q, a0_q[b], rx_q[pos][b]))
            for b in range(m):
                ops.append(cirq.CNOT(a1_w[b], a0_q[b]))

        _emit_zero_test_pair(ops, eval_q, hit_q, scratch_q, _correct_pos)
        ops.extend(reversed(eval_ops))

        s1_cur = _step_alpha_inv_virtual(ops, s1_cur, taps)
        s2_cur = _step_alpha_inv_virtual(ops, s2_cur, taps)
        s2_cur = _step_alpha_inv_virtual(ops, s2_cur, taps)
        a1_cur = _step_alpha_inv_virtual(ops, a1_cur, taps)
    ops.append(cirq.X(eval_q[0]))
    _emit_wire_permutation(ops, s1_cur, sigma1_q)
    _emit_wire_permutation(ops, s2_cur, sigma2_q)
    _emit_wire_permutation(ops, a1_cur, a1_q)

    # Clean uncomputation of affine precomputation and sigma1, sigma2 using untouched synd_q.
    ops.extend(reversed(affine_ops))
    ops.extend(reversed(keq_ops))

    circ = cirq.Circuit(ops)
    if compress:
        circ = compress_cnot_circuit(circ)
    return circ, {"rx": rx_q, "synd": synd_q, "anc": all_anc}


def simulate_classical_reversible(circuit: cirq.Circuit, init_bits: dict[cirq.Qid, int]) -> dict[cirq.Qid, int]:
    """Exact bit-level execution of a {X, CNOT, CCX} Cirq circuit."""
    state = dict(init_bits)
    for op in circuit.all_operations():
        g = op.gate
        qs = op.qubits
        if g == cirq.CNOT:
            state[qs[1]] ^= state[qs[0]]
        elif g == cirq.CCX:
            state[qs[2]] ^= state[qs[0]] & state[qs[1]]
        elif g == cirq.X:
            state[qs[0]] ^= 1
        else:
            raise ValueError(f"Unsupported non-classical gate: {op}")
    return state


@dataclass(frozen=True)
class GateStats:
    name: str
    m: int
    ccx_count: int
    cnot_count: int
    ancilla_qubits: int
    total_qubits: int
    depth: int


def circuit_stats(name: str, m: int, circuit: cirq.Circuit, n_anc: int) -> GateStats:
    ccx = sum(1 for op in circuit.all_operations() if op.gate == cirq.CCX)
    cnot = sum(1 for op in circuit.all_operations() if op.gate == cirq.CNOT)
    return GateStats(
        name=name,
        m=m,
        ccx_count=ccx,
        cnot_count=cnot,
        ancilla_qubits=n_anc,
        total_qubits=len(circuit.all_qubits()),
        depth=len(circuit),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    rows: list[GateStats] = []
    for m in (4, 6, 8):
        mc_raw, mr = build_karatsuba_mul_circuit(m, compress=False)
        mc_opt, _ = build_karatsuba_mul_circuit(m, compress=True)
        rows.append(circuit_stats("mul_raw", m, mc_raw, len(mr["anc"])))
        rows.append(circuit_stats("mul_compressed", m, mc_opt, len(mr["anc"])))
        ic_raw, ir = build_tower_inv_circuit(m, compress=False)
        ic_opt, _ = build_tower_inv_circuit(m, compress=True)
        rows.append(circuit_stats("inv_raw", m, ic_raw, len(ir["anc"])))
        rows.append(circuit_stats("inv_compressed", m, ic_opt, len(ir["anc"])))
    if args.as_json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
        return 0
    print(f"{'Circuit':<18} {'GF':<6} {'CCX':>5} {'CNOT':>6} {'AncQ':>5} {'TotQ':>5} {'Depth':>6}")
    print("-" * 57)
    for r in rows:
        print(f"{r.name:<18} 2^{r.m:<4} {r.ccx_count:>5} {r.cnot_count:>6} {r.ancilla_qubits:>5} {r.total_qubits:>5} {r.depth:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
