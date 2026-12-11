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

"""Clean-room gate-level reversible compiler for Benchmark II (DQI key equation).

Compiles the in-place `(m + 1)`-bit/step delta-log reversible Berlekamp-Massey
key-equation solver over GF(2^m) (`m in {4, 6, 8, 12}`, arbitrary primitive poly)
into pure reversible Clifford+CCX (`{X, CX, CCX}`, zero T-gates, zero dirty
ancilla leakage) Cirq circuits and Kickmix (`.kmx`):

    |synd[0..2t-1]> |sigma_out[1..t]> |0...0>
      --> |synd[0..2t-1]> |sigma_out[1..t] XOR sigma[1..t]> |0...0>

where `sigma[0] = 1` is implicit and unconditional bijectivity holds on ALL
`(2^m)^(2t)` syndrome vectors, including uncorrectable random noise.

Key optimizations (targeting the quadratic `Q^2 * T` DQI metric):
  1. Mirror-pair single-array packing (`packed=True`, default): since
     `deg(sigma) <= L` and `deg(B) <= r + 1 - L` hold unconditionally on every
     BM step for ALL syndromes, `sigma[1..L]` (`P[j]`) and reversed
     `B[1..r+1-L]` (`P[r+2-k]`) share a SINGLE `(2t - 1)`-register array plus
     1 bit `b0 = B[0] in {0, 1}`, saving an entire `2t`-register polynomial
     (`839` qubits on `RS(4095, 4025, t=35)`!) with zero qubit movement for
     `B <- x * B` and the same `2(r + 1)` field multiplications per step.
  2. Zero-qubit `inv_reg` hoisting for `u_scale = flag ? scale_inv : scale`
     outside the inner coefficient loop (reusing idle `inv_reg`, saving
     `112,608 CCX` at `t=35` in unpacked mode and eliminating `v`-side swaps
     in packed mode with `+0` qubits).
  3. Implicit `sigma[0] = 1` saves `m` qubits in both working state and output.
  4. Virtual `delta <-> h_val[r]` wire relabelling (zero gates to log records).
  5. Deferred-uncompute forward tower inversion inside every division `num / den`
     (`inv_fwd` + `mul` + `inv_fwd_rev`, saving 78 CCX per division on GF(2^12)).
  6. Closed-form `r = 0` initialization (saves `m` history qubits + 4 divisions)
     and trimmed final step `r = 2t - 1` (saves `m + 1` history qubits + swap).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import cirq
import numpy as np

import cirq_gf2_tower as cgt
import gf2_circuits as gf2c
import gf2_tower12 as g12
import kickmix_bridge as kmx
import rs_decoder_cost as rs

DEFAULT_PRIMITIVE_POLYS: dict[int, int] = {
    4: 0x13,
    6: 0x43,
    8: 0x11D,
    12: g12.DEFAULT_GF4096_POLY,
}

INV_ANC_WIDTH: dict[int, int] = {
    4: 2,
    6: 6,
    8: 12,
    12: 18,
}


@dataclass(frozen=True)
class DeltaLogBMStats:
    """Exact qubit and gate counts for the delta-log reversible BM key-equation circuit."""

    m: int
    t: int
    poly: int
    num_qubits: int
    io_qubits: int
    anc_qubits: int
    history_qubits: int
    x_count: int
    cx_count: int
    ccx_count: int
    t_count: int = 0
    packed: bool = True

    @property
    def q2_ccx(self) -> int:
        return self.num_qubits * self.num_qubits * self.ccx_count


@dataclass(frozen=True)
class CompiledDeltaLogBM:
    """Compiled gate-level reversible BM circuit, register map, and optional .kmx."""

    m: int
    t: int
    poly: int
    circuit: cirq.Circuit
    registers: dict[str, list[cirq.LineQubit]]
    stats: DeltaLogBMStats
    kmx_text: str | None = None


@dataclass(frozen=True)
class DqiDecoderStats:
    """Exact qubit and gate counts for the unified end-to-end DQI RS decoder circuit."""

    m: int
    t: int
    n: int
    poly: int
    num_qubits: int
    io_qubits: int
    anc_qubits: int
    bm_anc_qubits: int
    cf_anc_qubits: int
    x_count: int
    cx_count: int
    ccx_count: int
    key_eq_ccx: int
    chien_forney_ccx: int
    t_count: int = 0
    packed: bool = True
    reuse_bm_anc: bool = True

    @property
    def q2_ccx(self) -> int:
        return self.num_qubits * self.num_qubits * self.ccx_count

    @property
    def qt_cost(self) -> int:
        return self.num_qubits * self.ccx_count


@dataclass(frozen=True)
class CompiledDqiDecoder:
    """Compiled end-to-end pure-quantum DQI RS decoder (`|synd> -> |locs, mags>`)."""

    m: int
    t: int
    n: int
    poly: int
    circuit: cirq.Circuit
    registers: dict[str, list[cirq.LineQubit]]
    stats: DqiDecoderStats
    kmx_text: str | None = None


def _emit_cswap_reg(
    ops: list[cirq.Operation],
    ctrl: cirq.Qid,
    a: Sequence[cirq.Qid],
    b: Sequence[cirq.Qid],
) -> None:
    """Pure Clifford+CCX controlled register swap (1 CCX + 2 CX per bit)."""
    for qa, qb in zip(a, b):
        ops.append(cirq.CX(qb, qa))
        ops.append(cirq.CCX(ctrl, qa, qb))
        ops.append(cirq.CX(qb, qa))


def _emit_cond_xor_reg(
    ops: list[cirq.Operation],
    ctrl: cirq.Qid,
    src: Sequence[cirq.Qid],
    dst: Sequence[cirq.Qid],
) -> None:
    """Emit `if ctrl: dst ^= src` (`len(src)` CCX)."""
    for qs, qd in zip(src, dst):
        ops.append(cirq.CCX(ctrl, qs, qd))


def _emit_xor_reg(
    ops: list[cirq.Operation],
    src: Sequence[cirq.Qid],
    dst: Sequence[cirq.Qid],
) -> None:
    for qs, qd in zip(src, dst):
        ops.append(cirq.CX(qs, qd))


def _emit_swap_reg(
    ops: list[cirq.Operation],
    a: Sequence[cirq.Qid],
    b: Sequence[cirq.Qid],
) -> None:
    """In-place 0-CCX Clifford register swap (`3 * len(a)` CNOTs)."""
    for qa, qb in zip(a, b):
        ops.append(cirq.CX(qb, qa))
        ops.append(cirq.CX(qa, qb))
        ops.append(cirq.CX(qb, qa))


def _emit_cond_add_const(
    ops: list[cirq.Operation],
    ctrl: cirq.Qid,
    l_q: Sequence[cirq.Qid],
    k_add: int,
    scratch: Sequence[cirq.Qid],
) -> None:
    """Single-pass Cuccaro constant adder: `if ctrl: l_q <- (l_q + k_add) mod 2^w`."""
    w = len(l_q)
    k = k_add & ((1 << w) - 1)
    if k == 0:
        return
    i0 = (k & -k).bit_length() - 1
    xs = l_q[i0:]
    kp = k >> i0
    ew = len(xs)
    if ew == 1:
        ops.append(cirq.CX(ctrl, xs[0]))
        return
    if ew == 2:
        ops.append(cirq.CCX(ctrl, xs[0], xs[1]))
        ops.append(cirq.CX(ctrl, xs[0]))
        if (kp >> 1) & 1:
            ops.append(cirq.CX(ctrl, xs[1]))
        return
    assert len(scratch) >= ew - 1
    c0 = scratch[0]
    ops.append(cirq.CCX(ctrl, xs[0], c0))
    c_prev = c0
    uncompute_tail: list[tuple[int, cirq.Qid, cirq.Qid, cirq.Qid]] = []
    for j in range(1, ew - 1):
        kb = (kp >> j) & 1
        if j == ew - 2 and kb == 0:
            ops.append(cirq.CCX(c_prev, xs[j], xs[ew - 1]))
            ops.append(cirq.CX(c_prev, xs[j]))
            break
        c_next = scratch[j]
        if kb == 0:
            ops.append(cirq.CCX(c_prev, xs[j], c_next))
            uncompute_tail.append((0, c_prev, xs[j], c_next))
        else:
            ops.append(cirq.CX(ctrl, c_next))
            ops.append(cirq.CX(c_next, xs[j]))
            ops.append(cirq.CX(c_next, c_prev))
            ops.append(cirq.CCX(xs[j], c_prev, c_next))
            uncompute_tail.append((1, c_prev, xs[j], c_next))
        c_prev = c_next
    else:
        ops.append(cirq.CX(c_prev, xs[ew - 1]))
    if (kp >> (ew - 1)) & 1:
        ops.append(cirq.CX(ctrl, xs[ew - 1]))
    for kind, cp, xj, cn in reversed(uncompute_tail):
        if kind == 0:
            ops.append(cirq.CCX(cp, xj, cn))
            ops.append(cirq.CX(cp, xj))
        else:
            ops.append(cirq.CCX(xj, cp, cn))
            ops.append(cirq.CX(cn, cp))
            ops.append(cirq.CX(cp, xj))
            ops.append(cirq.CX(ctrl, cn))
    ops.append(cirq.CCX(ctrl, xs[0], c0))
    ops.append(cirq.CX(ctrl, xs[0]))


def _build_le_const_ops(
    l_q: Sequence[cirq.Qid],
    bound: int,
    out_q: cirq.Qid,
    scratch: Sequence[cirq.Qid],
) -> tuple[list[cirq.Operation], list[cirq.Operation]]:
    """Build `(ladder_fwd, toggle_out)` ops for `out_q ^= (L <= bound)`."""
    w = len(l_q)
    mask = (1 << w) - 1
    if bound >= mask:
        return [], [cirq.X(out_q)]
    if bound < 0:
        return [], []
    c = mask - bound  # 1 <= c <= mask
    i0 = (c & -c).bit_length() - 1
    if i0 == w - 1:
        return [], [cirq.X(out_q), cirq.CX(l_q[w - 1], out_q)]

    fwd: list[cirq.Operation] = []
    prev = l_q[i0]
    s_idx = 0
    for i in range(i0 + 1, w - 1):
        dst = scratch[s_idx]
        s_idx += 1
        if (c >> i) & 1:
            fwd.append(cirq.X(l_q[i]))
            fwd.append(cirq.X(prev))
            fwd.append(cirq.CCX(l_q[i], prev, dst))
            fwd.append(cirq.X(prev))
            fwd.append(cirq.X(l_q[i]))
            fwd.append(cirq.X(dst))
        else:
            fwd.append(cirq.CCX(l_q[i], prev, dst))
        prev = dst

    i_last = w - 1
    if (c >> i_last) & 1:
        tail = [
            cirq.X(l_q[i_last]),
            cirq.X(prev),
            cirq.CCX(l_q[i_last], prev, out_q),
            cirq.X(prev),
            cirq.X(l_q[i_last]),
        ]
    else:
        tail = [cirq.CCX(l_q[i_last], prev, out_q), cirq.X(out_q)]
    return fwd, tail


def _emit_le_const_xor(
    ops: list[cirq.Operation],
    l_q: Sequence[cirq.Qid],
    bound: int,
    out_q: cirq.Qid,
    scratch: Sequence[cirq.Qid],
) -> None:
    """Emit `out_q ^= (L <= bound)` cleanly via carry-out of `L + (2^w - 1 - bound)`."""
    fwd, tail = _build_le_const_ops(l_q, bound, out_q, scratch)
    ops.extend(fwd)
    ops.extend(tail)
    ops.extend(reversed(fwd))


def _emit_le_const_pair(
    ops: list[cirq.Operation],
    l_q: Sequence[cirq.Qid],
    bound: int,
    out_q: cirq.Qid,
    scratch: Sequence[cirq.Qid],
    emit_body: Callable[[], None],
) -> None:
    """Toggle `out_q ^= (L <= bound)`, run `emit_body()`, then un-toggle while holding `scratch`."""
    fwd, tail = _build_le_const_ops(l_q, bound, out_q, scratch)
    ops.extend(fwd)
    ops.extend(tail)
    emit_body()
    ops.extend(reversed(tail))
    ops.extend(reversed(fwd))


def _emit_eq_const_xor(
    ops: list[cirq.Operation],
    addr_q: Sequence[cirq.Qid],
    val: int,
    out_q: cirq.Qid,
    scratch: Sequence[cirq.Qid],
) -> None:
    """Emit `out_q ^= (addr_q == val)` cleanly using `max(0, w - 2)` restored ancillas."""
    w = len(addr_q)
    assert 0 <= val < (1 << w)
    for b, q in enumerate(addr_q):
        if (val >> b) & 1:
            ops.append(cirq.X(q))
    cgt._emit_zero_test_xor(ops, list(addr_q), out_q, list(scratch))
    for b, q in enumerate(addr_q):
        if (val >> b) & 1:
            ops.append(cirq.X(q))


def _emit_cond_reflect_l(
    ops: list[cirq.Operation],
    ctrl: cirq.Qid,
    l_q: Sequence[cirq.Qid],
    r: int,
    scratch: Sequence[cirq.Qid],
) -> None:
    """Emit `if ctrl: L <- (r + 1 - L) mod 2^w` (involution: `~L + (r + 2)`)."""
    w = len(l_q)
    for q in l_q:
        ops.append(cirq.CX(ctrl, q))
    _emit_cond_add_const(ops, ctrl, l_q, r + 2, scratch)


def _compose_gf2_cols(a_cols: Sequence[int], b_cols: Sequence[int], m: int) -> list[int]:
    """Return column list for GF(2) matrix product `A * B`."""
    out: list[int] = []
    for c in range(m):
        bc = b_cols[c]
        acc = 0
        for r in range(m):
            if (bc >> r) & 1:
                acc ^= a_cols[r]
        out.append(acc)
    return out


class _GFArithEmitter:
    """Caches tower isomorphism & basis data for fast GF(2^m) mul and deferred-inv div."""

    def __init__(self, m: int, poly: int) -> None:
        if m not in INV_ANC_WIDTH:
            raise ValueError(f"Unsupported m={m}; expected one of {sorted(INV_ANC_WIDTH)}")
        self.m = m
        self.poly = poly
        self.inv_anc_w = INV_ANC_WIDTH[m]
        self.in_tower12 = m == 12
        self.tower_spec = cgt._toom4_tower12_spec(poly) if self.in_tower12 else None
        if self.tower_spec is not None:
            p_ops: list[cirq.Operation] = []
            cgt.emit_linear_inplace_cnot(
                p_ops, cirq.LineQubit.range(12), list(self.tower_spec.phi_cols)
            )
            self.phi_cx = len(p_ops)
            pi_ops: list[cirq.Operation] = []
            cgt.emit_linear_inplace_cnot(
                pi_ops, cirq.LineQubit.range(12), list(self.tower_spec.phi_inv_cols)
            )
            self.phi_inv_cx = len(pi_ops)
        else:
            self.phi_cx = 0
            self.phi_inv_cx = 0
        if m == 12:
            base_t12 = g12.build_tower12(poly, g12.DEFAULT_GF64_POLY)
            if self.tower_spec is not None:
                self._t12 = g12.Tower12(
                    poly=base_t12.poly,
                    sub_poly=base_t12.sub_poly,
                    nu=base_t12.nu,
                    fwd_cols=_compose_gf2_cols(
                        base_t12.fwd_cols, self.tower_spec.phi_inv_cols, 12
                    ),
                    inv_cols=_compose_gf2_cols(
                        self.tower_spec.phi_cols, base_t12.inv_cols, 12
                    ),
                )
            else:
                self._t12 = base_t12
            sp = g12.DEFAULT_GF64_POLY
            self._id6 = [1 << i for i in range(6)]
            self._sq6 = [g12._sub_sq(1 << i, 6, sp) for i in range(6)]
            self._nu_sq6 = [g12._sub_mul(self._t12.nu, c, 6, sp) for c in self._sq6]
            self._tower = None
        else:
            self._tower = gf2c.CompositeFieldTower(m, poly)
            self._t12 = None
        self.sq_cols: tuple[int, ...] = (
            tuple(self.tower_spec.sq_cols)
            if self.tower_spec is not None
            else tuple(g12._sub_mul(1 << b, 1 << b, m, poly) for b in range(m))
        )
        (
            self._inv_fwd_plan,
            self._inv_clean_plan,
            self._cond_inv_clean_plan,
            self._cond_inv_clean_split_plan,
        ) = self._build_inv_plans()

    def emit_wrap_regs(
        self, ops: list[cirq.Operation], regs: Sequence[Sequence[cirq.Qid]]
    ) -> None:
        """Apply forward GF(2^12)[poly] -> Toom-4 tower transform in-place when active."""
        if self.tower_spec is None:
            return
        phi_cols = list(self.tower_spec.phi_cols)
        for reg in regs:
            cgt.emit_linear_inplace_cnot(ops, list(reg), phi_cols)

    def _build_inv_plans(
        self,
    ) -> tuple[
        tuple[tuple[int, int, int, int], ...],
        tuple[tuple[int, int, int, int], ...],
        tuple[tuple[int, int, int, int], ...],
        tuple[tuple[int, int, int, int], ...],
    ]:
        """Build forward, clean, conditional-mask clean, and zero-extra-anc split inversion plans."""
        m = self.m
        k_half = m // 2
        qs = cirq.LineQubit.range(2 * m + self.inv_anc_w + 1 + k_half)
        a_q, out_q, anc_q = qs[:m], qs[m : 2 * m], qs[2 * m : 2 * m + self.inv_anc_w]
        cond_q = qs[2 * m + self.inv_anc_w]
        mask_q = qs[2 * m + self.inv_anc_w + 1 :]
        comp: list[cirq.Operation] = []
        out_ops: list[cirq.Operation] = []
        cond_out_ops: list[cirq.Operation] = []
        split_ops: list[cirq.Operation] = []
        if m == 12:
            assert self._t12 is not None
            sp = g12.DEFAULT_GF64_POLY
            norm_q, sub_anc, ninv_q = anc_q[:6], anc_q[6:12], anc_q[12:18]
            a0, a1 = a_q[:6], a_q[6:12]
            o0, o1 = out_q[:6], out_q[6:12]
            cgt.emit_linear_inplace_cnot(comp, a_q, self._t12.fwd_cols)
            cgt.emit_linear_xor(comp, a0, norm_q, self._sq6)
            cgt.emit_linear_xor(comp, a1, norm_q, self._nu_sq6)
            cgt.emit_gf_mul_xor(comp, a0, a1, norm_q, 6, sp)
            comp_norm_len = len(comp)
            g12._emit_gf64_inv_forward_only(comp, norm_q, ninv_q, sub_anc, sp)

            def _emit_t12_out(dst_ops: list[cirq.Operation], n_src: Sequence[cirq.Qid]) -> None:
                cgt.emit_linear_inplace_cnot(dst_ops, out_q, self._t12.fwd_cols)
                cgt.emit_gf_mul_linear_a_xor(dst_ops, n_src, a1, o1, self._id6, self._id6, 6, sp)
                for i in range(6):
                    dst_ops.append(cirq.CNOT(a1[i], a0[i]))
                cgt.emit_gf_mul_linear_a_xor(dst_ops, n_src, a0, o0, self._id6, self._id6, 6, sp)
                for i in range(6):
                    dst_ops.append(cirq.CNOT(a1[i], a0[i]))
                cgt.emit_linear_inplace_cnot(dst_ops, out_q, self._t12.inv_cols)

            _emit_t12_out(out_ops, ninv_q)
            for i in range(6):
                cond_out_ops.append(cirq.CCX(cond_q, ninv_q[i], mask_q[i]))
            _emit_t12_out(cond_out_ops, mask_q)
            for i in range(6):
                cond_out_ops.append(cirq.CCX(cond_q, ninv_q[i], mask_q[i]))

            # Zero-extra-ancilla split plan: uncompute GF(2^6) sub_anc temporarily so sub_anc serves as mask6.
            t6 = gf2c.CompositeFieldTower(6, sp)
            k3 = 3
            sp3 = t6.sub_poly
            id3 = [1 << i for i in range(k3)]
            sq3 = [g12._sub_sq(1 << i, k3, sp3) for i in range(k3)]
            sq3_2 = [g12._sub_sq(c, k3, sp3) for c in sq3]
            nu_sq3 = [g12._sub_mul(t6.nu, c, k3, sp3) for c in sq3]
            norm3, ninv3 = sub_anc[:3], sub_anc[3:6]
            n0, n1 = norm_q[:3], norm_q[3:6]
            sub_prep_ops: list[cirq.Operation] = []
            cgt.emit_linear_inplace_cnot(sub_prep_ops, norm_q, t6.fwd_cols)
            cgt.emit_linear_xor(sub_prep_ops, n0, norm3, sq3)
            cgt.emit_linear_xor(sub_prep_ops, n1, norm3, nu_sq3)
            cgt.emit_gf_mul_xor(sub_prep_ops, n0, n1, norm3, k3, sp3)
            cgt.emit_gf_self_mul_anf_xor(sub_prep_ops, norm3, ninv3, sq3, sq3_2, k3, sp3)
            sub_out_ops: list[cirq.Operation] = []
            cgt.emit_linear_inplace_cnot(sub_out_ops, ninv_q, t6.fwd_cols)
            cgt.emit_gf_mul_linear_a_xor(sub_out_ops, ninv3, n1, ninv_q[3:6], id3, id3, k3, sp3)
            for i in range(k3):
                sub_out_ops.append(cirq.CNOT(n1[i], n0[i]))
            cgt.emit_gf_mul_linear_a_xor(sub_out_ops, ninv3, n0, ninv_q[:3], id3, id3, k3, sp3)
            for i in range(k3):
                sub_out_ops.append(cirq.CNOT(n1[i], n0[i]))
            cgt.emit_linear_inplace_cnot(sub_out_ops, ninv_q, t6.inv_cols)

            comp_norm_ops = comp[:comp_norm_len]
            split_ops.extend(comp_norm_ops)
            split_ops.extend(sub_prep_ops)
            split_ops.extend(sub_out_ops)
            split_ops.extend(reversed(sub_prep_ops))
            for i in range(6):
                split_ops.append(cirq.CCX(cond_q, ninv_q[i], sub_anc[i]))
            _emit_t12_out(split_ops, sub_anc)
            for i in range(6):
                split_ops.append(cirq.CCX(cond_q, ninv_q[i], sub_anc[i]))
            split_ops.extend(sub_prep_ops)
            split_ops.extend(reversed(sub_out_ops))
            split_ops.extend(reversed(sub_prep_ops))
            split_ops.extend(reversed(comp_norm_ops))
        else:
            assert self._tower is not None
            tower = self._tower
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
            cgt.emit_linear_inplace_cnot(comp, a_q, tower.fwd_cols)
            cgt.emit_linear_xor(comp, a0, norm_q, sq_cols)
            cgt.emit_linear_xor(comp, a1, norm_q, nu_sq_cols)
            cgt.emit_gf_mul_xor(comp, a0, a1, norm_q, k, sp)
            if k == 3:
                cgt.emit_gf_self_mul_anf_xor(comp, norm_q, ninv_q, sq_cols, sq2_cols, k, sp)
            elif k == 4:
                cgt.emit_gf_self_mul_anf_xor(comp, norm_q, t_q, id_cols, sq_cols, k, sp)
                cgt.emit_gf_mul_linear_a_xor(comp, t_q, norm_q, ninv_q, sq2_cols, sq_cols, k, sp)
            ninv_cols = sq_cols if k == 2 else id_cols

            def _emit_sub_out(dst_ops: list[cirq.Operation], n_src: Sequence[cirq.Qid]) -> None:
                cgt.emit_linear_inplace_cnot(dst_ops, out_q, tower.fwd_cols)
                cgt.emit_gf_mul_linear_a_xor(dst_ops, n_src, a1, o1, ninv_cols, id_cols, k, sp)
                for i in range(k):
                    dst_ops.append(cirq.CNOT(a1[i], a0[i]))
                cgt.emit_gf_mul_linear_a_xor(dst_ops, n_src, a0, o0, ninv_cols, id_cols, k, sp)
                for i in range(k):
                    dst_ops.append(cirq.CNOT(a1[i], a0[i]))
                cgt.emit_linear_inplace_cnot(dst_ops, out_q, tower.inv_cols)

            _emit_sub_out(out_ops, ninv_q)
            for i in range(k):
                cond_out_ops.append(cirq.CCX(cond_q, ninv_q[i], mask_q[i]))
            _emit_sub_out(cond_out_ops, mask_q)
            for i in range(k):
                cond_out_ops.append(cirq.CCX(cond_q, ninv_q[i], mask_q[i]))

        def _compile(ops_seq: Sequence[cirq.Operation]) -> tuple[tuple[int, int, int, int], ...]:
            comp_circ = cgt.compress_cnot_circuit(cirq.Circuit(ops_seq))
            plan: list[tuple[int, int, int, int]] = []
            for op in comp_circ.all_operations():
                if op.gate == cirq.CCX:
                    q0, q1, q2 = op.qubits
                    plan.append((1, q0.x, q1.x, q2.x))
                elif op.gate in (cirq.CX, cirq.CNOT):
                    q0, q1 = op.qubits
                    plan.append((0, q0.x, q1.x, 0))
                else:
                    raise ValueError(f"Unexpected gate in inv plan: {op!r}")
            return tuple(plan)

        return (
            _compile(comp + out_ops),
            _compile(comp + out_ops + list(reversed(comp))),
            _compile(comp + cond_out_ops + list(reversed(comp))),
            _compile(split_ops) if split_ops else (),
        )

    def emit_mul_xor(
        self,
        ops: list[cirq.Operation],
        a_q: list[cirq.Qid],
        b_q: list[cirq.Qid],
        c_q: list[cirq.Qid],
    ) -> None:
        if self.in_tower12:
            cgt.emit_toom4_tower12_mul_xor(ops, a_q, b_q, c_q)
        else:
            cgt.emit_gf_mul_xor(ops, a_q, b_q, c_q, self.m, self.poly)

    def emit_sq_xor(
        self,
        ops: list[cirq.Operation],
        a_q: list[cirq.Qid],
        c_q: list[cirq.Qid],
    ) -> None:
        """Append zero-ancilla, zero-CCX `c ^= a^2` inside the active field basis."""
        cgt.emit_linear_xor(ops, a_q, c_q, list(self.sq_cols))

    @staticmethod
    def _emit_gate_plan(
        ops: list[cirq.Operation],
        plan: tuple[tuple[int, int, int, int], ...],
        all_q: list[cirq.Qid],
    ) -> None:
        for is_ccx, i0, i1, i2 in plan:
            if is_ccx:
                ops.append(cirq.CCX(all_q[i0], all_q[i1], all_q[i2]))
            else:
                ops.append(cirq.CNOT(all_q[i0], all_q[i1]))

    def emit_inv_fwd(
        self,
        ops: list[cirq.Operation],
        a_q: list[cirq.Qid],
        out_q: list[cirq.Qid],
        anc_q: list[cirq.Qid],
    ) -> None:
        """Forward-only tower inversion (0 -> 0); caller must reverse to restore `a_q`, `anc_q`."""
        self._emit_gate_plan(ops, self._inv_fwd_plan, list(a_q) + list(out_q) + list(anc_q))

    def emit_div_xor(
        self,
        ops: list[cirq.Operation],
        num_q: list[cirq.Qid],
        den_q: list[cirq.Qid],
        dst_q: list[cirq.Qid],
        inv_reg: list[cirq.Qid],
        inv_anc: list[cirq.Qid],
    ) -> None:
        """Clean `dst ^= num * den^-1` (with `0^-1 = 0`) restoring `den`, `inv_reg`, `inv_anc`."""
        inv_ops: list[cirq.Operation] = []
        self.emit_inv_fwd(inv_ops, den_q, inv_reg, inv_anc)
        ops.extend(inv_ops)
        self.emit_mul_xor(ops, num_q, inv_reg, dst_q)
        ops.extend(reversed(inv_ops))

    def emit_inv_clean_xor(
        self,
        ops: list[cirq.Operation],
        src_q: list[cirq.Qid],
        dst_q: list[cirq.Qid],
        tmp_reg: list[cirq.Qid] | None,
        inv_anc: list[cirq.Qid],
    ) -> None:
        """Deferred-uncompute clean `dst ^= src^-1` (`0^-1 = 0`) restoring `src` and `inv_anc`."""
        del tmp_reg
        self._emit_gate_plan(ops, self._inv_clean_plan, list(src_q) + list(dst_q) + list(inv_anc))

    def emit_cond_inv_clean_xor(
        self,
        ops: list[cirq.Operation],
        cond_q: cirq.Qid,
        src_q: list[cirq.Qid],
        dst_q: list[cirq.Qid],
        inv_anc: list[cirq.Qid],
        mask_k: list[cirq.Qid],
    ) -> None:
        """Clean `if cond_q: dst ^= src^-1` using `inv_anc_w + m//2` clean ancillas."""
        self._emit_gate_plan(
            ops,
            self._cond_inv_clean_plan,
            list(src_q) + list(dst_q) + list(inv_anc) + [cond_q] + list(mask_k),
        )

    def emit_cond_inv_clean_split_xor(
        self,
        ops: list[cirq.Operation],
        cond_q: cirq.Qid,
        src_q: list[cirq.Qid],
        dst_q: list[cirq.Qid],
        inv_anc: list[cirq.Qid],
    ) -> None:
        """Zero-extra-ancilla clean `if cond_q: dst ^= src^-1` for `m=12` (`inv_anc_w=18`)."""
        assert self._cond_inv_clean_split_plan
        self._emit_gate_plan(
            ops,
            self._cond_inv_clean_split_plan,
            list(src_q) + list(dst_q) + list(inv_anc) + [cond_q],
        )


def _perm_pow(perm: Sequence[int], exp: int) -> list[int]:
    """Return `perm` composed with itself `exp` times in O(len(perm) * log(exp)) ops."""
    k = len(perm)
    res = list(range(k))
    base = list(perm)
    e = exp
    while e > 0:
        if e & 1:
            res = [res[p] for p in base]
        e >>= 1
        if e > 0:
            base = [base[p] for p in base]
    return res


def _count_ops(ops: Sequence[cirq.Operation]) -> tuple[int, int, int]:
    x_c = cx_c = ccx_c = 0
    for op in ops:
        g = op.gate
        if g == cirq.X:
            x_c += 1
        elif g in (cirq.CX, cirq.CNOT):
            cx_c += 1
        elif g in (cirq.CCX, cirq.TOFFOLI):
            ccx_c += 1
        else:
            raise ValueError(f"Unexpected non-Clifford+CCX gate: {op!r}")
    return x_c, cx_c, ccx_c


def _packed_pool_width(inv_anc_w: int, len_bits: int, m: int) -> int:
    """Clean pool shared by `le_j`, `gt_jp`, `st_l_anc`, plus any >m overflow."""
    # `inv_anc` reuses `tmp + cur_h_vals[r-1]` (or `tmp + pool` at drop_last/inline) = 2*m.
    # `st_r_anc` reuses `cur_h_vals[r-1][:st_w]` in Step 6a and `scale_inv`/`inv_reg` in `copy_ops`.
    # `c2_flag` reuses `tmp[0]` (clean during j=1 and after L1521 mul uncompute); `in_c2` uses
    # `cur_h_vals[r-1][m-1]` when `st_w <= m - 1` (and `st_l_anc[-1]` at drop_last).
    st_w = max(0, len_bits - 1)
    need_c2 = 0 if (m >= 2 and st_w <= m - 1) else 1
    need_st = 2 + st_w + need_c2 + max(0, st_w - m)
    need_inv = max(0, inv_anc_w - 2 * m)
    return max(need_st, need_inv)


class _UnaryStepper:
    """Iterative Babbush unary-iteration equality stepper keeping `addr_q` unflipped.

    Maintains `leaf_q == (addr_q == v)` across monotonic (ascending or descending)
    sequences of constants `v` using `< 2` CCX amortized per step and `max(0, w-1)`
    clean ancillas. Two steppers can safely share the same read-only `addr_q`.
    """

    def __init__(
        self,
        ops: list[cirq.Operation],
        addr_q: Sequence[cirq.Qid],
        anc_q: Sequence[cirq.Qid],
    ) -> None:
        self._ops = ops
        self._addr = list(addr_q)
        self._w = len(self._addr)
        self._anc = list(anc_q[: max(0, self._w - 1)])
        assert len(self._anc) == max(0, self._w - 1)
        self._cur_v: int | None = None

    def _toggle_level(self, k: int, v: int) -> None:
        """Compute or uncompute `anc[k-1]` (`1 <= k <= w-1`) assuming `parent(k)` is live."""
        b = self._w - 1 - k
        bit_val = (v >> b) & 1
        qb = self._addr[b]
        dst = self._anc[k - 1]
        if k == 1:
            msb_q = self._addr[self._w - 1]
            msb_val = (v >> (self._w - 1)) & 1
            if msb_val == 0:
                self._ops.append(cirq.X(msb_q))
            if bit_val == 0:
                self._ops.append(cirq.X(qb))
            self._ops.append(cirq.CCX(msb_q, qb, dst))
            if bit_val == 0:
                self._ops.append(cirq.X(qb))
            if msb_val == 0:
                self._ops.append(cirq.X(msb_q))
        else:
            parent = self._anc[k - 2]
            if bit_val == 0:
                self._ops.append(cirq.X(qb))
            self._ops.append(cirq.CCX(parent, qb, dst))
            if bit_val == 0:
                self._ops.append(cirq.X(qb))

    def _flip_level(self, k: int, v_old: int) -> None:
        """Flip `anc[k-1]` from bit `b` to `1-b` at 0 CCX cost via CX from `parent(k)`."""
        dst = self._anc[k - 1]
        if k == 1:
            msb_q = self._addr[self._w - 1]
            if ((v_old >> (self._w - 1)) & 1) == 0:
                self._ops.append(cirq.X(msb_q))
                self._ops.append(cirq.CX(msb_q, dst))
                self._ops.append(cirq.X(msb_q))
            else:
                self._ops.append(cirq.CX(msb_q, dst))
        else:
            self._ops.append(cirq.CX(self._anc[k - 2], dst))

    def step_to(self, v: int) -> tuple[cirq.Qid, bool]:
        """Advance to `addr_q == v`; returns `(qubit, inverted)` (True iff `w==1` and `v==0`)."""
        w = self._w
        assert 0 <= v < (1 << w)
        if w == 1:
            self._cur_v = v
            return self._addr[0], (v == 0)
        if self._cur_v is None:
            for k in range(1, w):
                self._toggle_level(k, v)
            self._cur_v = v
            return self._anc[w - 2], False
        if v == self._cur_v:
            return self._anc[w - 2], False
        diff = self._cur_v ^ v
        high_bit = diff.bit_length() - 1
        k_diff = w - 1 - high_bit  # 0 = MSB .. w-1 = LSB
        if k_diff == 0:
            for k in range(w - 1, 0, -1):
                self._toggle_level(k, self._cur_v)
            for k in range(1, w):
                self._toggle_level(k, v)
        else:
            for k in range(w - 1, k_diff, -1):
                self._toggle_level(k, self._cur_v)
            self._flip_level(k_diff, self._cur_v)
            for k in range(k_diff + 1, w):
                self._toggle_level(k, v)
        self._cur_v = v
        return self._anc[w - 2], False

    def xor_eq_into(self, v: int, dst: cirq.Qid) -> None:
        """Advance to `v` and emit `dst ^= (addr_q == v)`."""
        q, inv = self.step_to(v)
        if inv:
            self._ops.append(cirq.X(dst))
        self._ops.append(cirq.CX(q, dst))

    def close(self) -> None:
        """Uncompute all active prefix ancillas back to `|0>`."""
        if self._cur_v is not None and self._w >= 2:
            for k in range(self._w - 1, 0, -1):
                self._toggle_level(k, self._cur_v)
        self._cur_v = None


@lru_cache(maxsize=None)
def _best_gt_clear_mode(r: int, w_r: int) -> str:
    """Choose the cheapest clean `gt_jp` clearing strategy (`step_r`, `step_l`, or `le_const`)."""
    half = (r + 1) // 2
    if half <= 1:
        return "skip"
    bound = r + 1 - half
    lq = cirq.LineQubit.range(w_r)
    le_q = cirq.LineQubit(w_r)
    gt_q = cirq.LineQubit(w_r + 1)
    scr_l = cirq.LineQubit.range(w_r + 2, w_r + 2 + w_r)
    scr_r = cirq.LineQubit.range(w_r + 2 + w_r, w_r + 2 + 2 * w_r)

    def _cost(mode: str) -> tuple[int, int, int]:
        ops: list[cirq.Operation] = []
        st_l = _UnaryStepper(ops, lq, scr_l[: max(0, w_r - 1)])
        st_r = _UnaryStepper(ops, lq, scr_r[: max(0, w_r - 1)])
        for j in range(1, half + 1):
            st_l.xor_eq_into(j - 1, le_q)
            if j >= 2:
                st_r.xor_eq_into(r + 2 - j, gt_q)
        ops.append(cirq.X(le_q))
        if mode == "step_r":
            ops.append(cirq.CX(le_q, gt_q))
            for v_gt in range(bound, half - 1, -1):
                st_r.xor_eq_into(v_gt, gt_q)
            st_r.close()
        elif mode == "step_l":
            st_r.close()
            ops.append(cirq.CX(le_q, gt_q))
            for v_gt in range(half, bound + 1):
                st_l.xor_eq_into(v_gt, gt_q)
        else:
            st_r.close()
            _emit_le_const_xor(ops, lq, bound, gt_q, scr_l)
        for j in range(half, 0, -1):
            _, inv_eq = st_l.step_to(j - 1)
            if inv_eq:
                ops.append(cirq.X(le_q))
                ops.append(cirq.X(le_q))
        st_l.close()
        x_c, cx_c, ccx_c = _count_ops(ops)
        return (ccx_c, cx_c, x_c)

    return min(("step_r", "step_l", "le_const"), key=_cost)


def _bm_drop_r2_hist(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether Step r=2 clears cur_delta in-place (`m + pool >= inv_anc_w`) to drop h_vals[0]."""
    if 2 * t < 4:
        return False
    if not packed:
        return True
    len_bits = max(1, (2 * t - 1).bit_length())
    return m + _packed_pool_width(inv_anc_w, len_bits, m) >= inv_anc_w


def _bm_drop_last_hist(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether Step r=2t-2 skips h_vals swap (`scale_inv` holds r_last delta, `-m Q`)."""
    if t < 3:
        return False
    if not packed:
        return True
    two_t = 2 * t
    len_bits = max(1, (two_t - 1).bit_length())
    st_w = max(0, len_bits - 1)
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m)
    d2 = _bm_drop_r2_hist(m, inv_anc_w, t, packed)
    d3 = _bm_drop_r3_hist(m, inv_anc_w, t, packed)
    d4 = _bm_drop_r4_hist(m, inv_anc_w, t, packed)
    d5 = _bm_drop_r5_hist(m, inv_anc_w, t, packed)
    d6 = _bm_drop_r6_hist(m, inv_anc_w, t, packed)
    if (two_t - 2 == 4) and d4:
        return False
    rem_h = two_t - 3 - int(d2) - int(d3) - int(d4) - int(d5) - int(d6) - 1
    if d6 and rem_h < 23:
        return False
    if d5 and rem_h < 11:
        return False
    if d4 and rem_h < 1:
        return False
    return (st_w >= 2) and (m >= st_w) and (m + pool_w >= inv_anc_w)


def _bm_drop_r3_hist(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether Step r=3 clears cur_delta in-place (`m + pool - 2 >= inv_anc_w`) to drop h_vals."""
    if 2 * t < 6:
        return False
    if not packed:
        return False
    len_bits = max(1, (2 * t - 1).bit_length())
    st_w = max(0, len_bits - 1)
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m)
    return (st_w >= 3) and (m + pool_w - 2 >= inv_anc_w)


def _bm_drop_r4_hist(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether Step r=4 clears cur_delta in-place (`st_w >= 4` and `m + pool - 2 >= inv_anc_w`)."""
    if (not packed) or 2 * t < 8:
        return False
    len_bits = max(1, (2 * t - 1).bit_length())
    st_w = max(0, len_bits - 1)
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m)
    return (st_w >= 4) and (m + pool_w - 2 >= inv_anc_w)


def _bm_drop_r5_hist(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether Step r=5 clears cur_delta in-place (`st_w >= 4` and `m + pool - 2 >= inv_anc_w`)."""
    if (not packed) or 2 * t < 10:
        return False
    len_bits = max(1, (2 * t - 1).bit_length())
    st_w = max(0, len_bits - 1)
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m)
    return (st_w >= 4) and (m + pool_w - 2 >= inv_anc_w)


def _bm_drop_r6_hist(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether Step r=6 clears cur_delta in-place (`st_w >= 4` and `rem_h >= 23`)."""
    if (not packed) or 2 * t < 32 or m < 4:
        return False
    len_bits = max(1, (2 * t - 1).bit_length())
    st_w = max(0, len_bits - 1)
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m)
    rem_h = 2 * t - 3 - 5 - 1  # conservative future-register count after d2..d6 + d_last
    return (st_w >= 4) and (inv_anc_w <= 2 * m) and (m + pool_w - 2 >= inv_anc_w) and (rem_h >= 23)


def _bm_drop_scale_inv(m: int, inv_anc_w: int, t: int, packed: bool) -> bool:
    """Whether packed BM omits `scale_inv` (`-m Q`) via conditional `scale^-1` into `inv_reg`."""
    if (not packed) or t < 2:
        return False
    two_t = 2 * t
    len_bits = max(1, (two_t - 1).bit_length())
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m)
    d2 = _bm_drop_r2_hist(m, inv_anc_w, t, packed)
    d3 = _bm_drop_r3_hist(m, inv_anc_w, t, packed)
    d4 = _bm_drop_r4_hist(m, inv_anc_w, t, packed)
    d5 = _bm_drop_r5_hist(m, inv_anc_w, t, packed)
    d6 = _bm_drop_r6_hist(m, inv_anc_w, t, packed)
    d_last = _bm_drop_last_hist(m, inv_anc_w, t, packed)
    rem_h = max(0, two_t - 3 - int(d2) - int(d3) - int(d4) - int(d5) - int(d6) - int(d_last))
    k_half = m // 2
    if d6 and rem_h < 23:
        return False
    if d5 and rem_h < 12:
        return False
    if (d2 or d3 or d4) and rem_h < 1:
        return False
    if d_last:
        req_last = inv_anc_w if m == 12 else (inv_anc_w + k_half)
        if m + pool_w < req_last:
            return False
    if m + pool_w < inv_anc_w:
        return False
    return True


def _build_r5_num_den_ops(
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    h_flags: Sequence[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    q0: cirq.Qid,
    q1: cirq.Qid,
    h_scr: Sequence[Sequence[cirq.Qid]],
) -> list[cirq.Operation]:
    """Build `(scale_inv=num, tmp=den)` for the 7 nonzero rational states at BM Step r=5."""
    ops: list[cirq.Operation] = []
    f0, f1, f2, f3, f4, f5 = h_flags[0], h_flags[1], h_flags[2], h_flags[3], h_flags[4], h_flags[5]
    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10 = h_scr[:11]

    # c1 = (1,0,1,0,0,1): S1^2 / S0
    ops.append(cirq.CCX(f0, f2, q1))
    ops.append(cirq.CCX(q1, f5, q0))
    arith.emit_sq_xor(ops, synd[1], scale)
    _emit_cond_xor_reg(ops, q0, scale, scale_inv)
    _emit_cond_xor_reg(ops, q0, synd[0], tmp)
    arith.emit_sq_xor(ops, synd[1], scale)
    ops.append(cirq.CCX(q1, f5, q0))
    ops.append(cirq.CCX(f0, f2, q1))

    # c2 = (0,0,0,1,0,0): S4^2 / S3
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f0, f3, q0))
    ops.append(cirq.X(f0))
    arith.emit_sq_xor(ops, synd[4], scale)
    _emit_cond_xor_reg(ops, q0, scale, scale_inv)
    _emit_cond_xor_reg(ops, q0, synd[3], tmp)
    arith.emit_sq_xor(ops, synd[4], scale)
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f0, f3, q0))
    ops.append(cirq.X(f0))

    # c3 = (1,0,0,0,1,0): S1^5 / S0^4
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(f0, f2, q1))
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(q1, f4, q0))
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_mul_xor(ops, synd[1], inv_reg, h0)
    _emit_cond_xor_reg(ops, q0, h0, scale_inv)
    arith.emit_mul_xor(ops, synd[1], inv_reg, h0)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_sq_xor(ops, synd[0], scale)
    arith.emit_sq_xor(ops, scale, inv_reg)
    _emit_cond_xor_reg(ops, q0, inv_reg, tmp)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, synd[0], scale)
    ops.append(cirq.CCX(q1, f4, q0))
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(f0, f2, q1))
    ops.append(cirq.X(f2))

    # c4 = (0,0,1,0,0,0): S3^3 / S2^2
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f0, f2, q0))
    ops.append(cirq.X(f0))
    arith.emit_sq_xor(ops, synd[3], scale)
    arith.emit_mul_xor(ops, synd[3], scale, inv_reg)
    _emit_cond_xor_reg(ops, q0, inv_reg, scale_inv)
    arith.emit_mul_xor(ops, synd[3], scale, inv_reg)
    arith.emit_sq_xor(ops, synd[3], scale)
    arith.emit_sq_xor(ops, synd[2], scale)
    _emit_cond_xor_reg(ops, q0, scale, tmp)
    arith.emit_sq_xor(ops, synd[2], scale)
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f0, f2, q0))
    ops.append(cirq.X(f0))

    # c5..c7 share h0=S0^2*S3, h1=D3=h0^S1^3, h2=D2=S0*S2^S1^2, h3=S1*S3^S2^2.
    arith.emit_sq_xor(ops, synd[0], scale)
    arith.emit_mul_xor(ops, scale, synd[3], h0)
    arith.emit_sq_xor(ops, synd[0], scale)
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_mul_xor(ops, synd[1], scale, h1)
    _emit_xor_reg(ops, h0, h1)
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_mul_xor(ops, synd[0], synd[2], h2)
    arith.emit_sq_xor(ops, synd[1], h2)
    arith.emit_mul_xor(ops, synd[1], synd[3], h3)
    arith.emit_sq_xor(ops, synd[2], h3)

    # c5 = (0,1,0,0,1,0): (S1*S3*h3 ^ S2^4) / S1^3
    ops.append(cirq.CCX(f1, f4, q0))
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_mul_xor(ops, synd[1], scale, inv_reg)
    _emit_cond_xor_reg(ops, q0, inv_reg, tmp)
    arith.emit_mul_xor(ops, synd[1], scale, inv_reg)
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_mul_xor(ops, synd[1], synd[3], scale)
    arith.emit_mul_xor(ops, scale, h3, inv_reg)
    _emit_cond_xor_reg(ops, q0, inv_reg, scale_inv)
    arith.emit_mul_xor(ops, scale, h3, inv_reg)
    arith.emit_mul_xor(ops, synd[1], synd[3], scale)
    arith.emit_sq_xor(ops, synd[2], scale)
    arith.emit_sq_xor(ops, scale, inv_reg)
    _emit_cond_xor_reg(ops, q0, inv_reg, scale_inv)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, synd[2], scale)
    ops.append(cirq.CCX(f1, f4, q0))

    # c6 = (1,0,0,1,0,0): (D4^2 ^ S1^2*h0*h1) / (S0^4*h1)
    ops.append(cirq.CCX(f0, f3, q0))
    arith.emit_sq_xor(ops, synd[0], inv_reg)
    arith.emit_mul_xor(ops, synd[0], inv_reg, h10)
    arith.emit_sq_xor(ops, synd[0], inv_reg)
    arith.emit_sq_xor(ops, h10, inv_reg)
    arith.emit_sq_xor(ops, synd[4], scale)
    arith.emit_mul_xor(ops, scale, inv_reg, h9)
    arith.emit_sq_xor(ops, synd[4], scale)
    arith.emit_sq_xor(ops, h10, inv_reg)
    arith.emit_sq_xor(ops, synd[0], inv_reg)
    arith.emit_mul_xor(ops, synd[0], inv_reg, h10)
    arith.emit_sq_xor(ops, synd[0], inv_reg)
    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, inv_reg, h9)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, synd[1], scale)

    arith.emit_sq_xor(ops, synd[1], scale)
    arith.emit_mul_xor(ops, scale, h0, inv_reg)
    arith.emit_mul_xor(ops, inv_reg, h1, h9)
    arith.emit_mul_xor(ops, scale, h0, inv_reg)
    arith.emit_sq_xor(ops, synd[1], scale)
    _emit_cond_xor_reg(ops, q0, h9, scale_inv)

    arith.emit_sq_xor(ops, synd[0], scale)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_mul_xor(ops, inv_reg, h1, h10)
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, synd[0], scale)
    _emit_cond_xor_reg(ops, q0, h10, tmp)
    ops.append(cirq.CCX(f0, f3, q0))

    # c7 = (1,0,1,0,1,0): S4 cancels identically -> (h0*U^2 ^ (h2^2^S1*h1)*(S1*h3)) / (S0^2*h2^2)
    ops.append(cirq.CCX(f0, f2, q1))
    ops.append(cirq.CCX(q1, f4, q0))
    arith.emit_mul_xor(ops, synd[0], synd[3], h4)
    arith.emit_mul_xor(ops, synd[1], synd[2], h4)
    arith.emit_sq_xor(ops, h4, scale)
    arith.emit_mul_xor(ops, h0, scale, h5)
    arith.emit_sq_xor(ops, h4, scale)
    arith.emit_sq_xor(ops, h2, h6)
    arith.emit_mul_xor(ops, synd[1], h1, h6)
    arith.emit_mul_xor(ops, synd[1], h3, h7)
    arith.emit_mul_xor(ops, h6, h7, h5)
    _emit_cond_xor_reg(ops, q0, h5, scale_inv)

    arith.emit_sq_xor(ops, h2, scale)
    arith.emit_sq_xor(ops, synd[0], inv_reg)
    arith.emit_mul_xor(ops, scale, inv_reg, h8)
    arith.emit_sq_xor(ops, synd[0], inv_reg)
    arith.emit_sq_xor(ops, h2, scale)
    _emit_cond_xor_reg(ops, q0, h8, tmp)
    ops.append(cirq.CCX(q1, f4, q0))
    ops.append(cirq.CCX(f0, f2, q1))
    return ops


def _emit_clear_r5_delta(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    h_flags: Sequence[cirq.Qid],
    cur_delta: list[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    q0: cirq.Qid,
    q1: cirq.Qid,
    inv_anc_div: list[cirq.Qid],
    h_scr: Sequence[Sequence[cirq.Qid]],
) -> None:
    """Clear post-CSWAP delta at r=5 to |0> via 1 div over all 15 reachable (f0..f5) states."""
    build_ops = _build_r5_num_den_ops(
        arith, synd, h_flags, scale, scale_inv, inv_reg, tmp, q0, q1, h_scr,
    )
    ops.extend(build_ops)
    arith.emit_div_xor(ops, scale_inv, tmp, cur_delta, inv_reg, inv_anc_div)
    ops.extend(reversed(build_ops))

    f0, f1, f2, f3, f4, f5 = h_flags[0], h_flags[1], h_flags[2], h_flags[3], h_flags[4], h_flags[5]
    # Clear f5==0, L>=3 linear terms: S5 on (f4 | f3 | (~f0 & f2)), S2^2 on (~f0 & f2).
    _emit_cond_xor_reg(ops, f4, synd[5], cur_delta)
    _emit_cond_xor_reg(ops, f3, synd[5], cur_delta)
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f0, f2, q0))
    ops.append(cirq.X(f0))
    _emit_cond_xor_reg(ops, q0, synd[5], cur_delta)
    arith.emit_sq_xor(ops, synd[2], scale)
    _emit_cond_xor_reg(ops, q0, scale, cur_delta)
    arith.emit_sq_xor(ops, synd[2], scale)
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f0, f2, q0))
    ops.append(cirq.X(f0))

    # Clear f5==1 terms: f2?S2 : f1?S1 : f0?S0 : 1 (q0 = f5 & ~f2).
    ops.append(cirq.CCX(f5, f2, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[2], cur_delta)
    ops.append(cirq.CCX(f5, f2, tmp[0]))
    ops.append(cirq.CCX(f5, f1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[1], cur_delta)
    ops.append(cirq.CCX(f5, f1, tmp[0]))

    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(f5, f2, q0))
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(q0, f0, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[0], cur_delta)
    ops.append(cirq.CCX(q0, f0, tmp[0]))
    ops.append(cirq.CX(f0, tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CCX(q0, tmp[0], cur_delta[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.CX(f0, tmp[0]))
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(f5, f2, q0))
    ops.append(cirq.X(f2))


def _emit_r4_num_xor(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    q0: cirq.Qid,
    q1: cirq.Qid,
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
) -> None:
    """XOR Step r=4 muxed fraction numerator into `scale_inv` cleanly (`scale, inv_reg, tmp` restored)."""
    arith.emit_sq_xor(ops, synd[1], scale)
    _emit_cond_xor_reg(ops, q0, scale, scale_inv)
    arith.emit_sq_xor(ops, synd[3], scale)
    ops.append(cirq.CCX(q0, q1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], scale, scale_inv)
    ops.append(cirq.CCX(q0, q1, tmp[0]))
    arith.emit_sq_xor(ops, synd[3], scale)

    arith.emit_sq_xor(ops, scale, inv_reg)
    ops.append(cirq.X(q0))
    ops.append(cirq.CCX(q0, q1, tmp[0]))
    ops.append(cirq.X(q0))
    _emit_cond_xor_reg(ops, tmp[0], inv_reg, scale_inv)
    ops.append(cirq.X(q0))
    ops.append(cirq.CCX(q0, q1, tmp[0]))
    ops.append(cirq.X(q0))
    arith.emit_sq_xor(ops, scale, inv_reg)
    arith.emit_sq_xor(ops, synd[1], scale)


def _emit_r4_den_xor(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    q0: cirq.Qid,
    q1: cirq.Qid,
    scale: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
) -> None:
    """XOR Step r=4 muxed fraction denominator into `tmp` cleanly (`scale, inv_reg` restored)."""
    arith.emit_sq_xor(ops, synd[0], scale)
    arith.emit_mul_xor(ops, synd[0], scale, inv_reg)
    arith.emit_sq_xor(ops, synd[0], scale)

    _emit_cond_xor_reg(ops, q0, synd[0], tmp)
    ops.append(cirq.X(q0))
    ops.append(cirq.CCX(q0, q1, scale[0]))
    ops.append(cirq.X(q0))
    _emit_cond_xor_reg(ops, scale[0], inv_reg, tmp)
    ops.append(cirq.X(q0))
    ops.append(cirq.CCX(q0, q1, scale[0]))
    ops.append(cirq.X(q0))

    arith.emit_sq_xor(ops, synd[0], scale)
    arith.emit_mul_xor(ops, synd[0], scale, inv_reg)
    arith.emit_sq_xor(ops, synd[0], scale)

    _emit_xor_reg(ops, synd[0], inv_reg)
    _emit_xor_reg(ops, synd[2], inv_reg)
    ops.append(cirq.CCX(q0, q1, scale[0]))
    _emit_cond_xor_reg(ops, scale[0], inv_reg, tmp)
    ops.append(cirq.CCX(q0, q1, scale[0]))
    _emit_xor_reg(ops, synd[2], inv_reg)
    _emit_xor_reg(ops, synd[0], inv_reg)


def _emit_clear_r4_delta(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    h_flags: Sequence[cirq.Qid],
    cur_delta: list[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    q0: cirq.Qid,
    q1: cirq.Qid,
    inv_anc_div: list[cirq.Qid],
) -> None:
    """Clear post-CSWAP delta at r=4 to |0> via 1 div over 11 reachable (f0..f4) states."""
    f0, f1, f2, f3, f4 = h_flags[0], h_flags[1], h_flags[2], h_flags[3], h_flags[4]
    # Encode c_A=(f4&f0&f2)->(1,0), c_B=(~f4&~f0&f2)->(1,1), c_C=(f0&f3)->(0,1), else (0,0).
    ops.append(cirq.CX(f0, q1))
    ops.append(cirq.CX(f4, q1))
    ops.append(cirq.X(q1))
    ops.append(cirq.CCX(f2, q1, q0))
    ops.append(cirq.X(q1))
    ops.append(cirq.CX(f4, q1))
    ops.append(cirq.CX(f0, q1))
    ops.append(cirq.CCX(f0, f3, q1))
    ops.append(cirq.X(f4))
    ops.append(cirq.CCX(q0, f4, q1))
    ops.append(cirq.X(f4))

    _emit_r4_num_xor(ops, arith, synd, q0, q1, scale, scale_inv, inv_reg, tmp)
    _emit_r4_den_xor(ops, arith, synd, q0, q1, scale, inv_reg, tmp)
    arith.emit_div_xor(ops, scale_inv, tmp, cur_delta, inv_reg, inv_anc_div)
    _emit_r4_den_xor(ops, arith, synd, q0, q1, scale, inv_reg, tmp)
    _emit_r4_num_xor(ops, arith, synd, q0, q1, scale, scale_inv, inv_reg, tmp)

    # Clear S4 on (f3 | c_B) while (q0, q1) hold, then uncompute (q0, q1).
    _emit_cond_xor_reg(ops, f3, synd[4], cur_delta)
    ops.append(cirq.CCX(q0, q1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[4], cur_delta)
    ops.append(cirq.CCX(q0, q1, tmp[0]))

    ops.append(cirq.X(f4))
    ops.append(cirq.CCX(q0, f4, q1))
    ops.append(cirq.X(f4))
    ops.append(cirq.CCX(f0, f3, q1))
    ops.append(cirq.CX(f0, q1))
    ops.append(cirq.CX(f4, q1))
    ops.append(cirq.X(q1))
    ops.append(cirq.CCX(f2, q1, q0))
    ops.append(cirq.X(q1))
    ops.append(cirq.CX(f4, q1))
    ops.append(cirq.CX(f0, q1))

    # Clear f4==1 terms: f2?S2 : f1?S1 : f0?S0 : 1 (using q0 = f4 & ~f2 to isolate f0&f2).
    ops.append(cirq.CCX(f4, f2, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[2], cur_delta)
    ops.append(cirq.CCX(f4, f2, tmp[0]))
    ops.append(cirq.CCX(f4, f1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[1], cur_delta)
    ops.append(cirq.CCX(f4, f1, tmp[0]))

    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(f4, f2, q0))
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(q0, f0, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[0], cur_delta)
    ops.append(cirq.CCX(q0, f0, tmp[0]))
    ops.append(cirq.CX(f0, tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CCX(q0, tmp[0], cur_delta[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.CX(f0, tmp[0]))
    ops.append(cirq.X(f2))
    ops.append(cirq.CCX(f4, f2, q0))
    ops.append(cirq.X(f2))


def _emit_clear_r3_delta(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    h_flags: Sequence[cirq.Qid],
    cur_delta: list[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    q_nf3_f0: cirq.Qid,
    q_nf0: cirq.Qid,
    inv_anc_div: list[cirq.Qid],
) -> None:
    """Clear post-CSWAP delta at r=3 to |0> using f2&f3==0 and d3=(f0?S1^3/S0^2 : S2^2/S1^f1*S1^2)."""
    f0, f1, f3 = h_flags[0], h_flags[1], h_flags[3]
    ops.append(cirq.X(f3))
    ops.append(cirq.CCX(f3, f0, q_nf3_f0))
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f3, f0, q_nf0))
    ops.append(cirq.X(f0))
    ops.append(cirq.X(f3))

    # Build num = (~f3) ? (f0 ? S1^3 : S2^2) : 0 in scale_inv, den = (f0 ? S0^2 : S1) in tmp.
    arith.emit_sq_xor(ops, synd[1], scale)
    _emit_cond_xor_reg(ops, q_nf3_f0, synd[1], tmp)
    arith.emit_mul_xor(ops, tmp, scale, scale_inv)
    _emit_cond_xor_reg(ops, q_nf3_f0, synd[1], tmp)
    arith.emit_sq_xor(ops, synd[1], scale)

    arith.emit_sq_xor(ops, synd[2], tmp)
    _emit_cond_xor_reg(ops, q_nf0, tmp, scale_inv)
    arith.emit_sq_xor(ops, synd[2], tmp)

    arith.emit_sq_xor(ops, synd[0], tmp)
    _emit_xor_reg(ops, synd[1], tmp)
    _emit_cond_xor_reg(ops, f0, synd[1], tmp)

    arith.emit_div_xor(ops, scale_inv, tmp, cur_delta, inv_reg, inv_anc_div)

    _emit_cond_xor_reg(ops, f0, synd[1], tmp)
    _emit_xor_reg(ops, synd[1], tmp)
    arith.emit_sq_xor(ops, synd[0], tmp)

    arith.emit_sq_xor(ops, synd[2], tmp)
    _emit_cond_xor_reg(ops, q_nf0, tmp, scale_inv)
    arith.emit_sq_xor(ops, synd[2], tmp)

    arith.emit_sq_xor(ops, synd[1], scale)
    _emit_cond_xor_reg(ops, q_nf3_f0, synd[1], tmp)
    arith.emit_mul_xor(ops, tmp, scale, scale_inv)
    _emit_cond_xor_reg(ops, q_nf3_f0, synd[1], tmp)
    arith.emit_sq_xor(ops, synd[1], scale)

    # Clear remaining (~f3 ? S3 ^ (~f0&f1 ? S1^2 : 0) : (f1 ? S1 : f0 ? S0 : 1)).
    _emit_xor_reg(ops, synd[3], cur_delta)
    _emit_cond_xor_reg(ops, f3, synd[3], cur_delta)
    arith.emit_sq_xor(ops, synd[1], scale)
    ops.append(cirq.CCX(q_nf0, f1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], scale, cur_delta)
    ops.append(cirq.CCX(q_nf0, f1, tmp[0]))
    arith.emit_sq_xor(ops, synd[1], scale)

    ops.append(cirq.CCX(f3, f1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[1], cur_delta)
    ops.append(cirq.CCX(f3, f1, tmp[0]))
    ops.append(cirq.CCX(f3, f0, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[0], cur_delta)
    ops.append(cirq.CCX(f3, f0, tmp[0]))

    ops.append(cirq.CX(f0, tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CCX(f3, tmp[0], cur_delta[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.CX(f0, tmp[0]))

    ops.append(cirq.X(f3))
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f3, f0, q_nf0))
    ops.append(cirq.X(f0))
    ops.append(cirq.CCX(f3, f0, q_nf3_f0))
    ops.append(cirq.X(f3))


def _emit_clear_r2_delta(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    h_flags: Sequence[cirq.Qid],
    cur_delta: list[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    inv_anc_div: list[cirq.Qid],
) -> None:
    """Clear post-CSWAP delta at r=2 to |0>: `(f2 ? S0^(f1?S1:0)^(~f0&~f1) : S2^(S1^2/S0))`."""
    f0, f1, f2 = h_flags[0], h_flags[1], h_flags[2]
    arith.emit_sq_xor(ops, synd[1], scale_inv)
    _emit_xor_reg(ops, scale_inv, tmp)
    _emit_cond_xor_reg(ops, f2, scale_inv, tmp)
    arith.emit_div_xor(ops, tmp, synd[0], cur_delta, inv_reg, inv_anc_div)
    _emit_cond_xor_reg(ops, f2, scale_inv, tmp)
    _emit_xor_reg(ops, scale_inv, tmp)
    arith.emit_sq_xor(ops, synd[1], scale_inv)

    _emit_xor_reg(ops, synd[2], cur_delta)
    _emit_cond_xor_reg(ops, f2, synd[2], cur_delta)
    _emit_cond_xor_reg(ops, f2, synd[0], cur_delta)
    ops.append(cirq.CCX(f2, f1, tmp[0]))
    _emit_cond_xor_reg(ops, tmp[0], synd[1], cur_delta)
    ops.append(cirq.CCX(f2, f1, tmp[0]))

    ops.append(cirq.CX(f0, tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CCX(f2, tmp[0], cur_delta[0]))
    ops.append(cirq.X(tmp[0]))
    ops.append(cirq.CX(f1, tmp[0]))
    ops.append(cirq.CX(f0, tmp[0]))


def _emit_clear_r6_delta(
    ops: list[cirq.Operation],
    arith: _GFArithEmitter,
    synd: Sequence[Sequence[cirq.Qid]],
    h_flags: Sequence[cirq.Qid],
    cur_delta: list[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    q0: cirq.Qid,
    q1: cirq.Qid,
    q2: cirq.Qid,
    q3: cirq.Qid,
    inv_anc_div: list[cirq.Qid],
    h_scr: Sequence[Sequence[cirq.Qid]],
) -> None:
    """Clear post-CSWAP delta at r=6 to |0> across all 23 reachable `(f0..f6)` states."""
    f0, f1, f2, f3, f4, f5, f6 = (
        h_flags[0],
        h_flags[1],
        h_flags[2],
        h_flags[3],
        h_flags[4],
        h_flags[5],
        h_flags[6],
    )
    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18, h19 = (
        h_scr[:20]
    )

    # Clear pure linear & constant terms once: (~f6 & L >= 4) -> S6; (f6 == 1) -> S0..S4 / 1.
    ops.append(cirq.X(f6))
    ops.append(cirq.CCX(f6, f5, q2))
    ops.extend((cirq.X(f1), cirq.X(f2)))
    ops.extend((cirq.CCX(f1, f2, q0), cirq.CCX(q0, f4, q1), cirq.CCX(f6, q1, q2)))
    ops.extend((cirq.CCX(q0, f4, q1), cirq.CCX(f1, f2, q0)))
    ops.extend((cirq.X(f2), cirq.X(f1)))
    ops.append(cirq.X(f0))
    ops.extend((cirq.CCX(f0, f3, q0), cirq.CCX(f6, q0, q2), cirq.CCX(f0, f3, q0)))
    ops.append(cirq.X(f0))
    _emit_cond_xor_reg(ops, q2, synd[6], cur_delta)
    ops.append(cirq.X(f0))
    ops.extend((cirq.CCX(f0, f3, q0), cirq.CCX(f6, q0, q2), cirq.CCX(f0, f3, q0)))
    ops.append(cirq.X(f0))
    ops.extend((cirq.X(f1), cirq.X(f2)))
    ops.extend((cirq.CCX(f1, f2, q0), cirq.CCX(q0, f4, q1), cirq.CCX(f6, q1, q2)))
    ops.extend((cirq.CCX(q0, f4, q1), cirq.CCX(f1, f2, q0)))
    ops.extend((cirq.X(f2), cirq.X(f1)))
    ops.append(cirq.CCX(f6, f5, q2))
    ops.append(cirq.X(f6))

    ops.append(cirq.CCX(f6, f4, q0))
    _emit_cond_xor_reg(ops, q0, synd[4], cur_delta)
    ops.append(cirq.CCX(f6, f4, q0))

    ops.append(cirq.CCX(f6, f3, q0))
    _emit_cond_xor_reg(ops, q0, synd[3], cur_delta)
    ops.append(cirq.CCX(f6, f3, q0))

    ops.append(cirq.X(f4))
    ops.extend((cirq.CCX(f6, f4, q0), cirq.CCX(q0, f2, q1)))
    _emit_cond_xor_reg(ops, q1, synd[2], cur_delta)
    ops.extend((cirq.CCX(q0, f2, q1), cirq.CCX(f6, f4, q0)))
    ops.extend((cirq.X(f2), cirq.X(f3)))
    ops.extend((cirq.CCX(f6, f4, q0), cirq.CCX(q0, f2, q1), cirq.CCX(q1, f3, q2)))
    ops.append(cirq.CCX(q2, f1, q3))
    _emit_cond_xor_reg(ops, q3, synd[1], cur_delta)
    ops.append(cirq.CCX(q2, f1, q3))
    ops.append(cirq.CCX(q2, f0, q3))
    _emit_cond_xor_reg(ops, q3, synd[0], cur_delta)
    ops.append(cirq.CCX(q2, f0, q3))
    ops.extend((cirq.X(f0), cirq.X(f1)))
    ops.extend((cirq.CCX(q2, f0, q3), cirq.CCX(q3, f1, cur_delta[0]), cirq.CCX(q2, f0, q3)))
    ops.extend((cirq.X(f1), cirq.X(f0)))
    ops.extend((cirq.CCX(q1, f3, q2), cirq.CCX(q0, f2, q1), cirq.CCX(f6, f4, q0)))
    ops.extend((cirq.X(f3), cirq.X(f2), cirq.X(f4)))

    # Compute shared rational terms across all 10 nonzero-denominator BM states at r=6.
    rat_ops: list[cirq.Operation] = []
    arith.emit_mul_xor(rat_ops, synd[1], synd[2], h0)  # p12
    arith.emit_mul_xor(rat_ops, synd[1], synd[4], h1)
    arith.emit_mul_xor(rat_ops, synd[2], synd[3], h1)  # p14 ^ p23
    arith.emit_mul_xor(rat_ops, synd[0], synd[2], h2)
    arith.emit_sq_xor(rat_ops, synd[1], h2)            # D2 = S0*S2 ^ S1^2
    arith.emit_mul_xor(rat_ops, synd[0], synd[3], h3)
    _emit_xor_reg(rat_ops, h0, h3)                     # C0 = S0*S3 ^ p12
    arith.emit_mul_xor(rat_ops, synd[1], synd[3], h4)  # p13
    arith.emit_mul_xor(rat_ops, synd[0], synd[4], h5)
    _emit_xor_reg(rat_ops, h4, h5)                     # d_c_base = p04 ^ p13
    arith.emit_sq_xor(rat_ops, synd[2], scale)
    arith.emit_mul_xor(rat_ops, synd[2], scale, h6)    # S2^3
    arith.emit_sq_xor(rat_ops, synd[2], scale)
    arith.emit_sq_xor(rat_ops, synd[4], scale)
    arith.emit_mul_xor(rat_ops, synd[4], scale, h7)    # S4^3
    arith.emit_sq_xor(rat_ops, synd[4], scale)
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    arith.emit_mul_xor(rat_ops, scale, synd[4], h8)    # S1^2 * S4
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    _emit_xor_reg(rat_ops, h6, h9)
    arith.emit_sq_xor(rat_ops, synd[3], scale)
    arith.emit_mul_xor(rat_ops, synd[0], scale, h9)    # num_A = S0*S3^2 ^ S2^3
    arith.emit_sq_xor(rat_ops, synd[3], scale)

    # #7 (0,1,0,0,0,1, f6=0): n_b = S3*(S1^2*S4 ^ S2^3 ^ p12*S3), d_b = S1^3
    _emit_xor_reg(rat_ops, h8, h10)
    _emit_xor_reg(rat_ops, h6, h10)
    arith.emit_mul_xor(rat_ops, h0, synd[3], h10)
    arith.emit_mul_xor(rat_ops, synd[3], h10, h11)
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    arith.emit_mul_xor(rat_ops, synd[1], scale, h12)
    arith.emit_sq_xor(rat_ops, synd[1], scale)

    # #9 (1,0,0,0,1,0, f6=0): n_c = S0^2*(S0*S5^2 ^ S2*S4^2) ^ (S1^2*S3)*(p14^p23), d_c = S0^2*(p04^p13)
    arith.emit_sq_xor(rat_ops, synd[5], scale)
    arith.emit_mul_xor(rat_ops, synd[0], scale, h13)
    arith.emit_sq_xor(rat_ops, synd[5], scale)
    arith.emit_sq_xor(rat_ops, synd[4], scale)
    arith.emit_mul_xor(rat_ops, synd[2], scale, h13)
    arith.emit_sq_xor(rat_ops, synd[4], scale)
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    arith.emit_mul_xor(rat_ops, scale, synd[3], h14)
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    arith.emit_sq_xor(rat_ops, synd[0], scale)
    arith.emit_mul_xor(rat_ops, scale, h13, h15)
    arith.emit_mul_xor(rat_ops, scale, h5, h16)
    arith.emit_sq_xor(rat_ops, synd[0], scale)
    arith.emit_mul_xor(rat_ops, h14, h1, h15)

    # #10 (1,0,1,0,0,1, f6=0): n_d = S4*(S0*num_A ^ p13*D2) ^ (S3*C0)*(p13^S2^2), d_d = D2^2
    arith.emit_mul_xor(rat_ops, synd[0], h9, h17)
    arith.emit_mul_xor(rat_ops, h4, h2, h17)
    arith.emit_mul_xor(rat_ops, synd[4], h17, h18)
    arith.emit_mul_xor(rat_ops, synd[3], h3, h19)
    _emit_xor_reg(rat_ops, h4, scale)
    arith.emit_sq_xor(rat_ops, synd[2], scale)
    arith.emit_mul_xor(rat_ops, h19, scale, h18)
    arith.emit_sq_xor(rat_ops, synd[2], scale)
    _emit_xor_reg(rat_ops, h4, scale)

    # Route the 10 disjoint states into (scale_inv=num, tmp=den):
    # #1 (0,0,0,0,1,0, 0): ~f6 & ~f0 & ~f1 & f4 -> S5^2 / S4
    rat_ops.extend((cirq.X(f6), cirq.X(f0), cirq.X(f1)))
    rat_ops.extend((cirq.CCX(f6, f0, q0), cirq.CCX(f1, f4, q1), cirq.CCX(q0, q1, q2)))
    arith.emit_sq_xor(rat_ops, synd[5], scale)
    _emit_cond_xor_reg(rat_ops, q2, scale, scale_inv)
    _emit_cond_xor_reg(rat_ops, q2, synd[4], tmp)
    arith.emit_sq_xor(rat_ops, synd[5], scale)
    rat_ops.extend((cirq.CCX(q0, q1, q2), cirq.CCX(f1, f4, q1), cirq.CCX(f6, f0, q0)))
    rat_ops.extend((cirq.X(f1), cirq.X(f0), cirq.X(f6)))

    # #2 (0,0,0,1,0,0, 0): ~f0 & f3 -> S4^3 / S3^2
    rat_ops.append(cirq.X(f0))
    rat_ops.append(cirq.CCX(f0, f3, q0))
    arith.emit_sq_xor(rat_ops, synd[3], scale)
    _emit_cond_xor_reg(rat_ops, q0, h7, scale_inv)
    _emit_cond_xor_reg(rat_ops, q0, scale, tmp)
    arith.emit_sq_xor(rat_ops, synd[3], scale)
    rat_ops.append(cirq.CCX(f0, f3, q0))
    rat_ops.append(cirq.X(f0))

    # #3 (1,0,0,0,0,1, 0): f0 & ~f2 & f5 -> (S1^2*S4) / S0^2
    rat_ops.append(cirq.X(f2))
    rat_ops.extend((cirq.CCX(f0, f2, q0), cirq.CCX(q0, f5, q1)))
    arith.emit_sq_xor(rat_ops, synd[0], scale)
    _emit_cond_xor_reg(rat_ops, q1, h8, scale_inv)
    _emit_cond_xor_reg(rat_ops, q1, scale, tmp)
    arith.emit_sq_xor(rat_ops, synd[0], scale)
    rat_ops.extend((cirq.CCX(q0, f5, q1), cirq.CCX(f0, f2, q0)))
    rat_ops.append(cirq.X(f2))

    # #4 (1,0,1,0,0,0, 1): f6 & f0 & f2 & ~f4 -> S1^2 / S0
    rat_ops.append(cirq.X(f4))
    rat_ops.extend((cirq.CCX(f6, f0, q0), cirq.CCX(f2, f4, q1), cirq.CCX(q0, q1, q2)))
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    _emit_cond_xor_reg(rat_ops, q2, scale, scale_inv)
    _emit_cond_xor_reg(rat_ops, q2, synd[0], tmp)
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    rat_ops.extend((cirq.CCX(q0, q1, q2), cirq.CCX(f2, f4, q1), cirq.CCX(f6, f0, q0)))
    rat_ops.append(cirq.X(f4))

    # #5 (1,0,0,1,0,0, 1): f6 & f3 -> p12 / S0
    rat_ops.append(cirq.CCX(f6, f3, q0))
    _emit_cond_xor_reg(rat_ops, q0, h0, scale_inv)
    _emit_cond_xor_reg(rat_ops, q0, synd[0], tmp)
    rat_ops.append(cirq.CCX(f6, f3, q0))

    # #6 (0,1,0,0,1,0, 1): f6 & f1 & f4 -> S2^3 / S1^2
    rat_ops.extend((cirq.CCX(f6, f1, q0), cirq.CCX(q0, f4, q1)))
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    _emit_cond_xor_reg(rat_ops, q1, h6, scale_inv)
    _emit_cond_xor_reg(rat_ops, q1, scale, tmp)
    arith.emit_sq_xor(rat_ops, synd[1], scale)
    rat_ops.extend((cirq.CCX(q0, f4, q1), cirq.CCX(f6, f1, q0)))

    # #7 (0,1,0,0,0,1, 0): f1 & f5 -> n_b / d_b
    rat_ops.append(cirq.CCX(f1, f5, q0))
    _emit_cond_xor_reg(rat_ops, q0, h11, scale_inv)
    _emit_cond_xor_reg(rat_ops, q0, h12, tmp)
    rat_ops.append(cirq.CCX(f1, f5, q0))

    # #8 (1,0,1,0,1,0, 1): f6 & f0 & f4 -> num_A / D2
    rat_ops.extend((cirq.CCX(f6, f0, q0), cirq.CCX(q0, f4, q1)))
    _emit_cond_xor_reg(rat_ops, q1, h9, scale_inv)
    _emit_cond_xor_reg(rat_ops, q1, h2, tmp)
    rat_ops.extend((cirq.CCX(q0, f4, q1), cirq.CCX(f6, f0, q0)))

    # #9 (1,0,0,0,1,0, 0): ~f6 & f0 & ~f2 & f4 -> n_c / d_c
    rat_ops.extend((cirq.X(f6), cirq.X(f2)))
    rat_ops.extend((cirq.CCX(f6, f0, q0), cirq.CCX(f2, f4, q1), cirq.CCX(q0, q1, q2)))
    _emit_cond_xor_reg(rat_ops, q2, h15, scale_inv)
    _emit_cond_xor_reg(rat_ops, q2, h16, tmp)
    rat_ops.extend((cirq.CCX(q0, q1, q2), cirq.CCX(f2, f4, q1), cirq.CCX(f6, f0, q0)))
    rat_ops.extend((cirq.X(f2), cirq.X(f6)))

    # #10 (1,0,1,0,0,1, 0): f0 & f2 & f5 -> n_d / D2^2
    rat_ops.extend((cirq.CCX(f0, f2, q0), cirq.CCX(q0, f5, q1)))
    arith.emit_sq_xor(rat_ops, h2, scale)
    _emit_cond_xor_reg(rat_ops, q1, h18, scale_inv)
    _emit_cond_xor_reg(rat_ops, q1, scale, tmp)
    arith.emit_sq_xor(rat_ops, h2, scale)
    rat_ops.extend((cirq.CCX(q0, f5, q1), cirq.CCX(f0, f2, q0)))

    ops.extend(rat_ops)
    arith.emit_div_xor(ops, scale_inv, tmp, cur_delta, inv_reg, inv_anc_div)
    ops.extend(reversed(rat_ops))


def _emit_packed_bm(
    arith: _GFArithEmitter,
    synd: list[list[cirq.LineQubit]],
    sigma_out: list[list[cirq.LineQubit]],
    p_regs: list[list[cirq.LineQubit]],
    b0_q: cirq.LineQubit,
    b_scalar: list[cirq.LineQubit],
    l_reg: list[cirq.LineQubit],
    h_vals: list[list[cirq.LineQubit]],
    h_flags: list[cirq.LineQubit],
    delta: list[cirq.LineQubit],
    scale: list[cirq.LineQubit],
    scale_inv: list[cirq.LineQubit] | None,
    inv_reg: list[cirq.LineQubit],
    tmp: list[cirq.LineQubit],
    pool: list[cirq.LineQubit],
    t: int,
    bounded_deg_t: bool = False,
) -> tuple[list[cirq.Operation], list[cirq.Operation]]:
    """Build `(compute_ops, copy_ops)` for mirror-pair packed delta-log BM."""
    m = arith.m
    k_half = m // 2
    two_t = 2 * t
    w_l = len(l_reg)
    st_w = max(0, w_l - 1)
    le_j, gt_jp = pool[0], pool[1]
    p_off = 2
    st_l_anc = pool[p_off : p_off + st_w]
    p_off += st_w
    use_h_in_c2 = m >= 2 and st_w <= m - 1
    in_c2_pool = None if use_h_in_c2 else pool[p_off]
    if not use_h_in_c2:
        p_off += 1
    pool_spill = pool[p_off:]
    drop_r2 = _bm_drop_r2_hist(m, arith.inv_anc_w, t, packed=True)
    drop_r3 = _bm_drop_r3_hist(m, arith.inv_anc_w, t, packed=True)
    drop_r4 = _bm_drop_r4_hist(m, arith.inv_anc_w, t, packed=True)
    drop_r5 = _bm_drop_r5_hist(m, arith.inv_anc_w, t, packed=True)
    drop_r6 = _bm_drop_r6_hist(m, arith.inv_anc_w, t, packed=True)
    drop_last = _bm_drop_last_hist(m, arith.inv_anc_w, t, packed=True)
    drop_scale_inv = scale_inv is None
    cstep_r_anc = ((inv_reg if (drop_last or drop_scale_inv) else scale_inv) + pool_spill)[:st_w]
    cmp_scr = pool[1:]

    cur_delta = delta
    cur_h_vals = list(h_vals)
    ops: list[cirq.Operation] = []

    # ---- Step r = 0 (closed form, zero divisions, zero h_val[0] qubits) ----
    # If S[0] != 0: P[1]=S[0], b0=1, b=S[0], L=1. Else: P[1]=1, b0=0, b=1, L=0.
    f0 = h_flags[0]
    cgt._emit_zero_test_xor(ops, synd[0], f0, tmp)
    ops.append(cirq.X(f0))
    ops.append(cirq.X(p_regs[0][0]))
    ops.append(cirq.CX(f0, p_regs[0][0]))
    _emit_xor_reg(ops, synd[0], p_regs[0])
    ops.append(cirq.CX(f0, b0_q))
    ops.append(cirq.X(b_scalar[0]))
    ops.append(cirq.CX(f0, b_scalar[0]))
    _emit_xor_reg(ops, synd[0], b_scalar)
    ops.append(cirq.CX(f0, l_reg[0]))

    def emit_packed_discrepancy(r_step: int) -> None:
        # Since 0 <= L <= r_step always, slice l_reg to active width w_r!
        w_r = min(w_l, max(1, r_step.bit_length()))
        l_r = l_reg[:w_r]
        st_l_r = st_l_anc[: max(0, w_r - 1)]
        _emit_xor_reg(ops, synd[r_step], cur_delta)
        if r_step == 1:
            # At r=1, p_regs[0] = (f0 ? S[0] : 1), so p_regs[0] * S[0] == S[0]^2 identically (0 CCX).
            arith.emit_sq_xor(ops, synd[0], cur_delta)
            return
        # By induction from r=0, L == 0 implies S[0..r_step-1] == 0, so j=1 never needs le_j masking.
        arith.emit_mul_xor(ops, p_regs[0], synd[r_step - 1], cur_delta)
        k_max = min(r_step, t) if bounded_deg_t else r_step
        ops.append(cirq.X(le_j))
        stepper = _UnaryStepper(ops, l_r, st_l_r)
        stepper.xor_eq_into(0, le_j)  # le_j == (L >= 1) entering j=2
        for j in range(2, k_max + 1):
            stepper.xor_eq_into(j - 1, le_j)  # le_j == (j <= L)
            _emit_cond_xor_reg(ops, le_j, p_regs[j - 1], tmp)
            arith.emit_mul_xor(ops, tmp, synd[r_step - j], cur_delta)
            _emit_cond_xor_reg(ops, le_j, p_regs[j - 1], tmp)
        if k_max < r_step:
            stepper.close()
            _emit_le_const_xor(ops, l_r, k_max - 1, le_j, st_l_r)
            ops.append(cirq.X(le_j))
        else:
            stepper.xor_eq_into(r_step, le_j)  # clears le_j to 0 unconditionally
            stepper.close()

    # ---- Intermediate steps r = 1 .. 2t - 2 ----
    for r in range(1, two_t - 1):
        flag_r = h_flags[r]
        w_r = min(w_l, max(1, r.bit_length()))
        w_r1 = min(w_l, max(1, (r + 1).bit_length()))
        l_r = l_reg[:w_r]
        l_r1 = l_reg[:w_r1]
        h_idx = r - 2 - int(drop_r2) - int(drop_r3) - int(drop_r4) - int(drop_r5) - int(drop_r6)
        inline_r3 = r == 3 and drop_r3
        inline_r4 = r == 4 and drop_r4
        inline_r5 = r == 5 and drop_r5
        inline_r6 = r == 6 and drop_r6
        inline_step = inline_r3 or inline_r4 or inline_r5 or inline_r6
        drop_last_step = (r == two_t - 2) and drop_last
        no_h_step = inline_step or drop_last_step
        step_h = (
            scale_inv
            if (r == 1 or (r == 2 and drop_r2) or no_h_step)
            else cur_h_vals[h_idx]
        )
        st_l_r = st_l_anc[: max(0, w_r - 1)]
        eq_scr = st_l_anc[: max(0, w_r - 2)]
        st_r_r = (
            st_l_anc[max(0, w_r - 1) : 2 * max(0, w_r - 1)]
            if inline_step
            else ([] if (drop_last_step or step_h is None) else (step_h + pool_spill)[: max(0, w_r - 1)])
        )
        # `tmp[0]` is strictly clean during j=1 and after L1521 `mul` uncomputation on all steps.
        c2_flag = tmp[0]
        in_c2 = (
            st_l_anc[2]
            if inline_r3
            else (
                (st_l_anc[4] if st_w >= 5 else cur_h_vals[0][0])
                if (inline_r4 or inline_r5 or inline_r6)
                else (
                    st_l_anc[-1]
                    if drop_last_step
                    else ((step_h[m - 1] if step_h is not None else in_c2_pool) if use_h_in_c2 else in_c2_pool)
                )
            )
        )
        inv_anc_r = (
            (tmp + pool)[: arith.inv_anc_w]
            if ((r == 2 and drop_r2) or no_h_step or step_h is None)
            else (tmp + step_h + pool)[: arith.inv_anc_w]
        )

        # 1. Discrepancy gated by unary-stepped `le_j = (j <= L)`.
        emit_packed_discrepancy(r)

        # 2. flag_r = (delta != 0) AND (L <= r // 2) via zero-test pair (halves CCXs).
        nz_q, le_q = scale[0], scale[1]

        def _set_flag_r(step_r: int = r, l_slice: list[cirq.LineQubit] = l_r) -> None:
            ops.append(cirq.X(nz_q))
            _emit_le_const_pair(
                ops,
                l_slice,
                step_r // 2,
                le_q,
                inv_reg,
                lambda: ops.append(cirq.CCX(nz_q, le_q, flag_r)),
            )
            ops.append(cirq.X(nz_q))

        cgt._emit_zero_test_pair(ops, cur_delta, nz_q, tmp, _set_flag_r)

        # 3. scale = delta / b_scalar; since b_scalar != 0 ALWAYS, b_scalar / delta == scale^-1.
        arith.emit_div_xor(ops, cur_delta, b_scalar, scale, inv_reg, inv_anc_r)
        if r > 1:
            if not drop_scale_inv:
                assert scale_inv is not None
                arith.emit_inv_clean_xor(ops, scale, scale_inv, inv_reg, inv_anc_r)

                # 4. Zero-qubit hoist via shifted scale_inv ^= scale: saves CSWAP CXs cleanly.
                _emit_xor_reg(ops, scale, inv_reg)
                _emit_xor_reg(ops, scale, scale_inv)
                _emit_cond_xor_reg(ops, flag_r, scale_inv, inv_reg)
            else:
                if drop_last_step and m == 12:
                    arith.emit_cond_inv_clean_split_xor(
                        ops, flag_r, scale, inv_reg, (tmp + pool)[: arith.inv_anc_w]
                    )
                else:
                    if (not no_h_step) and step_h is not None:
                        cond_pool = tmp + step_h + pool
                    elif ((r == 2 and drop_r2) or inline_step) and cur_h_vals:
                        cond_pool = tmp + cur_h_vals[0] + pool
                    else:
                        cond_pool = tmp + pool
                    arith.emit_cond_inv_clean_xor(
                        ops,
                        flag_r,
                        scale,
                        inv_reg,
                        cond_pool[: arith.inv_anc_w],
                        cond_pool[arith.inv_anc_w : arith.inv_anc_w + k_half],
                    )
                ops.append(cirq.X(flag_r))
                _emit_cond_xor_reg(ops, flag_r, scale, inv_reg)
                ops.append(cirq.X(flag_r))

        if r == 1:
            # 5. Activate clean slot P[2] <- b0, then set b0 <- flag_1 (zero CCX!).
            ops.append(cirq.CX(b0_q, p_regs[r][0]))
            ops.append(cirq.CX(p_regs[r][0], b0_q))
            ops.append(cirq.CX(flag_r, b0_q))

        # 6a. Mirror-pair v-pass with lockstep ascending/descending UnarySteppers (or eq_const on drop_last).
        half = (r + 1) // 2
        ops.append(cirq.X(le_j))   # tracks (j <= L), starting at 1
        if half > 1:
            ops.append(cirq.X(gt_jp))  # tracks (L < jp), 1 at j=1 since L <= r < r+1
        if drop_last_step:
            for j in range(1, half + 1):
                jp = r + 2 - j
                u = p_regs[j - 1]
                v = p_regs[jp - 1]
                _emit_eq_const_xor(ops, l_r, j - 1, le_j, eq_scr)
                if j == 1:
                    ops.append(cirq.CCX(le_j, flag_r, c2_flag))
                    _emit_cond_xor_reg(ops, b0_q, scale, u)
                    ops.append(cirq.CX(b0_q, v[0]))
                    ops.append(cirq.CX(v[0], b0_q))
                    ops.append(cirq.CX(flag_r, b0_q))
                    _emit_cond_xor_reg(ops, c2_flag, u, v)
                    ops.append(cirq.CCX(le_j, flag_r, c2_flag))
                else:
                    need_c2 = not (r % 2 == 1 and j == half)
                    _emit_eq_const_xor(ops, l_r, jp, gt_jp, eq_scr)
                    ops.append(cirq.CCX(le_j, gt_jp, in_c2))
                    arith.emit_mul_xor(ops, scale, v, tmp)
                    _emit_cond_xor_reg(ops, in_c2, tmp, u)
                    _emit_cswap_reg(ops, flag_r, v, tmp)
                    arith.emit_mul_xor(ops, inv_reg, v, tmp)
                    if need_c2:
                        ops.append(cirq.CCX(in_c2, flag_r, c2_flag))
                        _emit_cond_xor_reg(ops, c2_flag, u, v)
                        ops.append(cirq.CCX(in_c2, flag_r, c2_flag))
                    ops.append(cirq.CCX(le_j, gt_jp, in_c2))
            ops.append(cirq.X(le_j))
            if half > 1:
                _emit_le_const_xor(ops, l_r, r + 1 - half, gt_jp, st_l_anc)
            step_l = _UnaryStepper(ops, l_r, st_l_r)
        else:
            step_l = _UnaryStepper(ops, l_r, st_l_r)
            step_r = _UnaryStepper(ops, l_r, st_r_r) if half > 1 else None
            for j in range(1, half + 1):
                jp = r + 2 - j
                u = p_regs[j - 1]
                v = p_regs[jp - 1]
                step_l.xor_eq_into(j - 1, le_j)
                if j == 1:
                    if r == 1:
                        # At r=1, flag_1==1 => L==0 => b0_old==0, so Step 5 moved b0_old -> v[0]
                        # cleanly at 0 CCX; moreover v[0] == b0_old == L so v[0] & le_j == v[0].
                        _emit_cond_xor_reg(ops, v[0], scale, u)
                    else:
                        # Consecutive BM length-jump theorem: b0_old==1 <=> flag_{r-1}==1 => L_r > r//2 => flag_r==0!
                        # Thus b0_old & flag_r == 0 identically (zero f1_q, zero_test_pair(v), or CSWAP needed!),
                        # and b0_old==1 => L>=1 == le_j so b0_q & le_j == b0_q across all m >= 4.
                        ops.append(cirq.CCX(le_j, flag_r, c2_flag))
                        _emit_cond_xor_reg(ops, b0_q, scale, u)
                        ops.append(cirq.CX(b0_q, v[0]))
                        ops.append(cirq.CX(v[0], b0_q))
                        ops.append(cirq.CX(flag_r, b0_q))
                        _emit_cond_xor_reg(ops, c2_flag, u, v)
                        ops.append(cirq.CCX(le_j, flag_r, c2_flag))
                else:
                    # When r is odd and j == half > r // 2, flag_r == 1 => L < j => c2_flag == 0.
                    assert step_r is not None
                    need_c2 = not (r % 2 == 1 and j == half)
                    step_r.xor_eq_into(jp, gt_jp)
                    ops.append(cirq.CCX(le_j, gt_jp, in_c2))
                    arith.emit_mul_xor(ops, scale, v, tmp)
                    _emit_cond_xor_reg(ops, in_c2, tmp, u)
                    _emit_cswap_reg(ops, flag_r, v, tmp)
                    arith.emit_mul_xor(ops, inv_reg, v, tmp)
                    if need_c2:
                        ops.append(cirq.CCX(in_c2, flag_r, c2_flag))
                        _emit_cond_xor_reg(ops, c2_flag, u, v)
                        ops.append(cirq.CCX(in_c2, flag_r, c2_flag))
                    ops.append(cirq.CCX(le_j, gt_jp, in_c2))
            # Keep step_l (and optionally step_r) open into transition! Flip le_j -> (L <= half - 1);
            # clear gt_jp via the cheapest among step_r, step_l, or cur_h_vals[r-1]-backed le_const.
            ops.append(cirq.X(le_j))
            gt_mode = _best_gt_clear_mode(r, w_r)
            if gt_mode == "step_r" and step_r is not None:
                ops.append(cirq.CX(le_j, gt_jp))
                for v_gt in range(r + 1 - half, half - 1, -1):
                    step_r.xor_eq_into(v_gt, gt_jp)
                step_r.close()
            else:
                if step_r is not None:
                    step_r.close()
                if gt_mode == "step_l":
                    ops.append(cirq.CX(le_j, gt_jp))
                    for v_gt in range(half, r + 2 - half):
                        step_l.xor_eq_into(v_gt, gt_jp)
                elif gt_mode == "le_const":
                    if inline_step:
                        cmp_scr_no_l = st_l_anc[max(0, w_r - 1) :]
                    else:
                        assert step_h is not None
                        cmp_scr_no_l = step_h + pool_spill
                    _emit_le_const_xor(ops, l_r, r + 1 - half, gt_jp, cmp_scr_no_l)

        # 6b. Mirror-pair descending u-pass reusing open step_l & idle step_h (s_u).
        # At half == 1 only j=1 executes; when no_h_step drops h_vals, CSWAP(in_c3,scale,inv_reg) replaces s_u.
        use_su = (half > 1) and (not no_h_step)
        odd_r = r % 2 == 1
        s_u = step_h
        in_c3 = gt_jp
        if use_su:
            _emit_xor_reg(ops, scale, s_u)
            _emit_xor_reg(ops, scale, inv_reg)
        if odd_r:
            ops.append(cirq.CX(flag_r, in_c3))
        else:
            ops.append(cirq.CCX(le_j, flag_r, in_c3))
        if use_su:
            if odd_r:
                _emit_xor_reg(ops, inv_reg, s_u)
            else:
                _emit_cond_xor_reg(ops, le_j, inv_reg, s_u)
        for j in range(half, 0, -1):
            jp = r + 2 - j
            u = p_regs[j - 1]
            v = p_regs[jp - 1]
            if j == 1:
                # `in_c3 == 1` at `j == 1` implies `flag_r == 1 and L == 0`, where `u == 1` and `v == 0`.
                ops.append(cirq.CX(in_c3, u[0]))
                _emit_cond_xor_reg(ops, in_c3, scale, v)
            else:
                arith.emit_mul_xor(ops, scale, u, tmp)
                _emit_cswap_reg(ops, in_c3, u, tmp)
                if use_su:
                    arith.emit_mul_xor(ops, s_u, u, tmp)
                else:
                    _emit_cswap_reg(ops, in_c3, scale, inv_reg)
                    arith.emit_mul_xor(ops, scale, u, tmp)
                    _emit_cswap_reg(ops, in_c3, scale, inv_reg)
                _emit_cswap_reg(ops, in_c3, u, v)

            eq_q, inv_eq = step_l.step_to(j - 1)
            if inv_eq:
                ops.append(cirq.X(eq_q))
            if r == 1:
                # At r=1, flag_1==1 => L==0 => eq_q==1 identically.
                ops.append(cirq.CX(flag_r, in_c3))
            else:
                ops.append(cirq.CCX(eq_q, flag_r, in_c3))
            if use_su:
                _emit_cond_xor_reg(ops, eq_q, inv_reg, s_u)
            # Clear le_j == (L <= half - 1) across j = half..1 at 0 CCX before closing step_l.
            ops.append(cirq.CX(eq_q, le_j))
            if inv_eq:
                ops.append(cirq.X(eq_q))
        step_l.close()
        # Both in_c3 -> 0, le_j -> 0, and s_u -> scale are now automatically restored cleanly!
        if use_su:
            _emit_xor_reg(ops, scale, inv_reg)
            _emit_xor_reg(ops, scale, s_u)

        # Center singleton j == jp = (r + 2) // 2 when r is even (flag=1 implies j > L!).
        if r % 2 == 0:
            c_reg = p_regs[(r + 2) // 2 - 1]
            arith.emit_mul_xor(ops, scale, c_reg, tmp)
            _emit_cswap_reg(ops, flag_r, c_reg, tmp)
            arith.emit_mul_xor(ops, inv_reg, c_reg, tmp)

        # 7. Restore inv_reg -> |0> and uncompute clean inversion.
        if r > 1:
            if not drop_scale_inv:
                assert scale_inv is not None
                _emit_cond_xor_reg(ops, flag_r, scale_inv, inv_reg)
                _emit_xor_reg(ops, scale, scale_inv)
                _emit_xor_reg(ops, scale, inv_reg)
                arith.emit_inv_clean_xor(ops, scale, scale_inv, inv_reg, inv_anc_r)
            else:
                ops.append(cirq.X(flag_r))
                _emit_cond_xor_reg(ops, flag_r, scale, inv_reg)
                ops.append(cirq.X(flag_r))
                if drop_last_step and m == 12:
                    arith.emit_cond_inv_clean_split_xor(
                        ops, flag_r, scale, inv_reg, (tmp + pool)[: arith.inv_anc_w]
                    )
                else:
                    if (not no_h_step) and step_h is not None:
                        cond_pool = tmp + step_h + pool
                    elif ((r == 2 and drop_r2) or inline_step) and cur_h_vals:
                        cond_pool = tmp + cur_h_vals[0] + pool
                    else:
                        cond_pool = tmp + pool
                    arith.emit_cond_inv_clean_xor(
                        ops,
                        flag_r,
                        scale,
                        inv_reg,
                        cond_pool[: arith.inv_anc_w],
                        cond_pool[arith.inv_anc_w : arith.inv_anc_w + k_half],
                    )
        arith.emit_div_xor(ops, cur_delta, b_scalar, scale, inv_reg, inv_anc_r)

        # 8. Update b_scalar; clear r=1..5 delta, keep r=2t-2 in delta, else swap h_vals.
        _emit_cswap_reg(ops, flag_r, cur_delta, b_scalar)
        if r == 1:
            arith.emit_sq_xor(ops, synd[0], cur_delta)
            _emit_xor_reg(ops, synd[1], cur_delta)
            _emit_cond_xor_reg(ops, flag_r, synd[1], cur_delta)
            ops.append(cirq.CX(flag_r, cur_delta[0]))
        elif r == 2 and drop_r2:
            num_r2 = cur_h_vals[0] if drop_scale_inv else scale_inv
            assert num_r2 is not None
            _emit_clear_r2_delta(
                ops, arith, synd, h_flags, cur_delta, scale, num_r2, inv_reg, tmp,
                (scale + pool)[: arith.inv_anc_w],
            )
        elif r == 3 and drop_r3:
            num_r3 = cur_h_vals[0] if drop_scale_inv else scale_inv
            assert num_r3 is not None
            _emit_clear_r3_delta(
                ops, arith, synd, h_flags, cur_delta, scale, num_r3, inv_reg, tmp,
                pool[0], pool[1], (scale + pool[2:])[: arith.inv_anc_w],
            )
        elif r == 4 and drop_r4:
            num_r4 = cur_h_vals[0] if drop_scale_inv else scale_inv
            assert num_r4 is not None
            _emit_clear_r4_delta(
                ops, arith, synd, h_flags, cur_delta, scale, num_r4, inv_reg, tmp,
                pool[0], pool[1], (scale + pool[2:])[: arith.inv_anc_w],
            )
        elif r == 5 and drop_r5:
            num_r5 = cur_h_vals[11] if drop_scale_inv else scale_inv
            assert num_r5 is not None
            _emit_clear_r5_delta(
                ops, arith, synd, h_flags, cur_delta, scale, num_r5, inv_reg, tmp,
                pool[0], pool[1], (scale + pool[2:])[: arith.inv_anc_w], cur_h_vals,
            )
        elif r == 6 and drop_r6:
            num_r6 = cur_h_vals[22] if drop_scale_inv else scale_inv
            assert num_r6 is not None
            _emit_clear_r6_delta(
                ops, arith, synd, h_flags, cur_delta, scale, num_r6, inv_reg, tmp,
                pool[0], pool[1], pool[2], pool[3],
                (cur_h_vals[20] + cur_h_vals[21])[: arith.inv_anc_w], cur_h_vals,
            )
        elif r == two_t - 2 and drop_last:
            pass
        else:
            cur_delta, cur_h_vals[h_idx] = cur_h_vals[h_idx], cur_delta

        # 9. Update L <- (r + 1 - L) if flag_r (needed on r = 2t - 2 too for final step!).
        _emit_cond_reflect_l(ops, flag_r, l_r1, r, tmp + inv_reg)

    # ---- Final step r = 2t - 1 (compute delta & scale; XOR directly into sigma_out) ----
    r_last = two_t - 1
    if drop_last and drop_scale_inv:
        cur_delta = scale
        inv_anc_last = (tmp + pool)[: arith.inv_anc_w]
        emit_packed_discrepancy(r_last)
        arith.emit_inv_clean_xor(ops, b_scalar, inv_reg, None, inv_anc_last)
        arith.emit_mul_xor(ops, scale, inv_reg, tmp)
        _emit_swap_reg(ops, scale, tmp)
        arith.emit_mul_xor(ops, scale, b_scalar, tmp)
        arith.emit_inv_clean_xor(ops, b_scalar, inv_reg, None, inv_anc_last)
    else:
        if drop_last:
            assert scale_inv is not None
            cur_delta = scale_inv
            inv_anc_last = (tmp + pool)[: arith.inv_anc_w]
        elif drop_scale_inv:
            inv_anc_last = (tmp + pool)[: arith.inv_anc_w]
        else:
            assert scale_inv is not None
            inv_anc_last = (tmp + scale_inv + pool)[: arith.inv_anc_w]
        emit_packed_discrepancy(r_last)
        arith.emit_div_xor(ops, cur_delta, b_scalar, scale, inv_reg, inv_anc_last)

    # Clean output XOR using lockstep UnarySteppers (not doubled by adjoint reversal!).
    copy_ops: list[cirq.Operation] = []
    copy_ops.append(cirq.X(le_j))   # (j <= L)
    copy_ops.append(cirq.X(gt_jp))  # (L <= 2t - j), 1 at j=1 since L <= 2t-1
    cstep_l = _UnaryStepper(copy_ops, l_reg, st_l_anc)
    cstep_r = _UnaryStepper(copy_ops, l_reg, cstep_r_anc)
    for j in range(1, t + 1):
        out_j = sigma_out[j - 1]
        cstep_l.xor_eq_into(j - 1, le_j)
        _emit_cond_xor_reg(copy_ops, le_j, p_regs[j - 1], out_j)
        if j == 1:
            _emit_cond_xor_reg(copy_ops, b0_q, scale, out_j)
        else:
            cstep_r.xor_eq_into(two_t - j + 1, gt_jp)
            _emit_cond_xor_reg(copy_ops, gt_jp, p_regs[two_t - j], tmp)
            arith.emit_mul_xor(copy_ops, scale, tmp, out_j)
            _emit_cond_xor_reg(copy_ops, gt_jp, p_regs[two_t - j], tmp)
    cstep_r.close()
    cstep_l.close()
    copy_cmp_scr = st_l_anc + inv_reg
    _emit_le_const_xor(copy_ops, l_reg, t - 1, le_j, copy_cmp_scr)
    copy_ops.append(cirq.X(le_j))
    _emit_le_const_xor(copy_ops, l_reg, t, gt_jp, copy_cmp_scr)

    return ops, copy_ops


def _emit_unpacked_bm(
    arith: _GFArithEmitter,
    synd: list[list[cirq.Qid]],
    sigma_out: list[list[cirq.Qid]],
    sigma_regs: list[list[cirq.Qid]],
    b_regs: list[list[cirq.Qid]],
    b_scalar: list[cirq.Qid],
    l_reg: list[cirq.Qid],
    h_vals: list[list[cirq.Qid]],
    h_flags: list[cirq.Qid],
    delta: list[cirq.Qid],
    scale: list[cirq.Qid],
    scale_inv: list[cirq.Qid],
    inv_reg: list[cirq.Qid],
    tmp: list[cirq.Qid],
    inv_anc: list[cirq.Qid],
    t: int,
    bounded_deg_t: bool = False,
) -> tuple[list[cirq.Operation], list[cirq.Operation]]:
    """Build unpacked delta-log BM `(compute_ops, copy_ops)`."""
    two_t = 2 * t
    m = arith.m
    cur_b = list(b_regs)
    cur_delta = delta
    cur_h_vals = list(h_vals)
    compute_ops: list[cirq.Operation] = []

    # Step r = 0 (closed form).
    _emit_xor_reg(compute_ops, synd[0], sigma_regs[0])
    f0 = h_flags[0]
    cgt._emit_zero_test_xor(compute_ops, synd[0], f0, tmp)
    compute_ops.append(cirq.X(f0))
    compute_ops.append(cirq.CX(f0, cur_b[0][0]))
    compute_ops.append(cirq.X(cur_b[1][0]))
    compute_ops.append(cirq.CX(f0, cur_b[1][0]))
    compute_ops.append(cirq.X(b_scalar[0]))
    compute_ops.append(cirq.CX(f0, b_scalar[0]))
    _emit_xor_reg(compute_ops, synd[0], b_scalar)
    compute_ops.append(cirq.CX(f0, l_reg[0]))

    # Intermediate steps r = 1 .. 2t - 2 with zero-qubit inv_reg u_scale hoist.
    w_l = len(l_reg)
    for r in range(1, two_t - 1):
        flag_r = h_flags[r]
        w_r = min(w_l, max(1, r.bit_length()))
        w_r1 = min(w_l, max(1, (r + 1).bit_length()))
        l_r = l_reg[:w_r]
        l_r1 = l_reg[:w_r1]
        _emit_xor_reg(compute_ops, synd[r], cur_delta)
        if r == 1:
            arith.emit_sq_xor(compute_ops, synd[0], cur_delta)
        else:
            k_max = min(r, t) if bounded_deg_t else r
            for j in range(1, k_max + 1):
                arith.emit_mul_xor(compute_ops, sigma_regs[j - 1], synd[r - j], cur_delta)

        nz_q, le_q = scale[0], scale[1]

        def _set_unpacked_flag_r(step_r: int = r, l_slice: Sequence[cirq.Qid] = l_r) -> None:
            compute_ops.append(cirq.X(nz_q))
            _emit_le_const_pair(
                compute_ops,
                l_slice,
                step_r // 2,
                le_q,
                inv_reg,
                lambda: compute_ops.append(cirq.CCX(nz_q, le_q, flag_r)),
            )
            compute_ops.append(cirq.X(nz_q))

        cgt._emit_zero_test_pair(compute_ops, cur_delta, nz_q, tmp, _set_unpacked_flag_r)

        arith.emit_div_xor(compute_ops, cur_delta, b_scalar, scale, inv_reg, inv_anc)
        arith.emit_inv_clean_xor(compute_ops, scale, scale_inv, inv_reg, inv_anc)

        # Hoist u_scale = flag ? scale_inv : scale into inv_reg via shifted scale_inv ^= scale.
        _emit_xor_reg(compute_ops, scale, inv_reg)
        _emit_xor_reg(compute_ops, scale, scale_inv)
        _emit_cond_xor_reg(compute_ops, flag_r, scale_inv, inv_reg)

        cur_b = [cur_b[-1]] + cur_b[:-1]
        compute_ops.append(cirq.CX(flag_r, cur_b[0][0]))

        for j in range(1, r + 2):
            sj = sigma_regs[j - 1]
            bj = cur_b[j]
            arith.emit_mul_xor(compute_ops, scale, bj, tmp)
            _emit_xor_reg(compute_ops, tmp, sj)
            _emit_cswap_reg(compute_ops, flag_r, bj, tmp)
            arith.emit_mul_xor(compute_ops, inv_reg, bj, tmp)
            _emit_cond_xor_reg(compute_ops, flag_r, sj, bj)

        _emit_cond_xor_reg(compute_ops, flag_r, scale_inv, inv_reg)
        _emit_xor_reg(compute_ops, scale, scale_inv)
        _emit_xor_reg(compute_ops, scale, inv_reg)

        arith.emit_inv_clean_xor(compute_ops, scale, scale_inv, inv_reg, inv_anc)
        arith.emit_div_xor(compute_ops, cur_delta, b_scalar, scale, inv_reg, inv_anc)

        _emit_cswap_reg(compute_ops, flag_r, cur_delta, b_scalar)
        if r == 1:
            arith.emit_sq_xor(compute_ops, synd[0], cur_delta)
            _emit_xor_reg(compute_ops, synd[1], cur_delta)
            _emit_cond_xor_reg(compute_ops, flag_r, synd[1], cur_delta)
            compute_ops.append(cirq.CX(flag_r, cur_delta[0]))
        elif r == 2:
            _emit_clear_r2_delta(
                compute_ops, arith, synd, h_flags, cur_delta, scale, scale_inv, inv_reg, tmp, inv_anc
            )
        elif r == two_t - 2 and t >= 3:
            pass
        else:
            cur_delta, cur_h_vals[r - 3] = cur_h_vals[r - 3], cur_delta

        if r < two_t - 2:
            _emit_cond_reflect_l(compute_ops, flag_r, l_r1, r, tmp + inv_reg)

    # Final step r = 2t - 1.
    r_last = two_t - 1
    if t >= 3:
        cur_delta = scale_inv
    _emit_xor_reg(compute_ops, synd[r_last], cur_delta)
    if r_last == 1:
        arith.emit_sq_xor(compute_ops, synd[0], cur_delta)
    else:
        k_last = min(r_last, t) if bounded_deg_t else r_last
        for j in range(1, k_last + 1):
            arith.emit_mul_xor(compute_ops, sigma_regs[j - 1], synd[r_last - j], cur_delta)
    arith.emit_div_xor(compute_ops, cur_delta, b_scalar, scale, inv_reg, inv_anc)
    for j in range(1, t + 1):
        arith.emit_mul_xor(compute_ops, scale, cur_b[j - 1], sigma_regs[j - 1])

    copy_ops: list[cirq.Operation] = []
    for j in range(t):
        _emit_xor_reg(copy_ops, sigma_regs[j], sigma_out[j])
    return compute_ops, copy_ops


def _emit_delta_log_bm_on_pool(
    arith: _GFArithEmitter,
    synd: list[list[cirq.Qid]],
    sigma_out: list[list[cirq.Qid]],
    anc_pool: list[cirq.Qid],
    t: int,
    packed: bool,
    bounded_deg_t: bool = False,
) -> tuple[list[cirq.Operation], list[cirq.Operation], int, int]:
    """Wire delta-log BM inside a caller-supplied `anc_pool`, returning `(compute_ops, copy_ops, used_anc, hist_q)`."""
    two_t = 2 * t
    m = arith.m
    max_l = (two_t - 1) if packed else max(1, two_t - 2)
    len_bits = max(1, max_l.bit_length())
    off = 0

    def take(n: int) -> list[cirq.Qid]:
        nonlocal off
        qs = anc_pool[off : off + n]
        assert len(qs) == n
        off += n
        return qs

    if packed:
        p_regs = [take(m) for _ in range(two_t - 1)]
        b0_q = take(1)[0]
        sigma_regs, b_regs = [], []
    else:
        sigma_regs = [take(m) for _ in range(two_t - 1)]
        b_regs = [take(m) for _ in range(two_t)]
        p_regs, b0_q = [], None

    b_scalar = take(m)
    l_reg = take(len_bits)
    drop_r2 = _bm_drop_r2_hist(m, arith.inv_anc_w, t, packed)
    drop_r3 = _bm_drop_r3_hist(m, arith.inv_anc_w, t, packed)
    drop_r4 = _bm_drop_r4_hist(m, arith.inv_anc_w, t, packed)
    drop_r5 = _bm_drop_r5_hist(m, arith.inv_anc_w, t, packed)
    drop_r6 = _bm_drop_r6_hist(m, arith.inv_anc_w, t, packed)
    drop_last = _bm_drop_last_hist(m, arith.inv_anc_w, t, packed)
    drop_scale_inv = _bm_drop_scale_inv(m, arith.inv_anc_w, t, packed)
    h_vals = [
        take(m)
        for _ in range(
            max(0, two_t - 3 - int(drop_r2) - int(drop_r3) - int(drop_r4) - int(drop_r5) - int(drop_r6) - int(drop_last))
        )
    ]
    h_flags = take(two_t - 1)
    delta = take(m)
    scale = take(m)
    scale_inv = None if drop_scale_inv else take(m)
    inv_reg = take(m)
    tmp = take(m)
    pool_w = _packed_pool_width(arith.inv_anc_w, len_bits, m) if packed else arith.inv_anc_w
    pool = take(pool_w)
    hist_q = len(h_vals) * m + len(h_flags)

    if packed:
        assert b0_q is not None
        compute_ops, copy_ops = _emit_packed_bm(
            arith, synd, sigma_out, p_regs, b0_q, b_scalar, l_reg,
            h_vals, h_flags, delta, scale, scale_inv, inv_reg, tmp, pool, t,
            bounded_deg_t=bounded_deg_t,
        )
    else:
        assert scale_inv is not None
        compute_ops, copy_ops = _emit_unpacked_bm(
            arith, synd, sigma_out, sigma_regs, b_regs, b_scalar, l_reg,
            h_vals, h_flags, delta, scale, scale_inv, inv_reg, tmp, pool, t,
            bounded_deg_t=bounded_deg_t,
        )
    return compute_ops, copy_ops, off, hist_q


def _bm_anc_width(m: int, inv_anc_w: int, t: int, packed: bool) -> int:
    two_t = 2 * t
    max_l = (two_t - 1) if packed else max(1, two_t - 2)
    len_bits = max(1, max_l.bit_length())
    drop_r2 = _bm_drop_r2_hist(m, inv_anc_w, t, packed)
    drop_r3 = _bm_drop_r3_hist(m, inv_anc_w, t, packed)
    drop_r4 = _bm_drop_r4_hist(m, inv_anc_w, t, packed)
    drop_r5 = _bm_drop_r5_hist(m, inv_anc_w, t, packed)
    drop_r6 = _bm_drop_r6_hist(m, inv_anc_w, t, packed)
    drop_last = _bm_drop_last_hist(m, inv_anc_w, t, packed)
    drop_scale_inv = _bm_drop_scale_inv(m, inv_anc_w, t, packed)
    hist_q = (
        max(0, two_t - 3 - int(drop_r2) - int(drop_r3) - int(drop_r4) - int(drop_r5) - int(drop_r6) - int(drop_last)) * m
        + (two_t - 1)
    )
    pool_w = _packed_pool_width(inv_anc_w, len_bits, m) if packed else inv_anc_w
    poly_q = ((two_t - 1) * m + 1) if packed else ((two_t - 1) * m + two_t * m)
    scratch_m = 4 * m if drop_scale_inv else 5 * m
    return poly_q + m + len_bits + hist_q + scratch_m + pool_w


def compile_delta_log_bm(
    m: int,
    t: int,
    poly: int | None = None,
    emit_kmx: bool = True,
    packed: bool = True,
    bounded_deg_t: bool = False,
) -> CompiledDeltaLogBM:
    """Compile unconditional in-place delta-log reversible BM key-equation circuit.

    Args:
        m: Extension degree in `{4, 6, 8, 12}`.
        t: Error-correction capability (`>= 1`, consumes `2t` syndromes, outputs `sigma[1..t]`).
        poly: Primitive polynomial over GF(2) of degree `m` (defaults to standard per `m`).
        emit_kmx: Whether to serialize to Kickmix `.kmx` text (disable for large circuits).
        packed: If True (default), pack `sigma` and reversed `B` into one `(2t - 1)`-reg
            array + 1-bit `b0`, saving `849 Q` at `m=12, t=35`.
    """
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if poly is None:
        if m not in DEFAULT_PRIMITIVE_POLYS:
            raise ValueError(f"No default poly for m={m}")
        poly = DEFAULT_PRIMITIVE_POLYS[m]

    arith = _GFArithEmitter(m, poly)
    two_t = 2 * t
    bm_anc_w = _bm_anc_width(m, arith.inv_anc_w, t, packed)
    io_q = (two_t + t) * m
    all_q = cirq.LineQubit.range(io_q + bm_anc_w)
    synd = [all_q[j * m : (j + 1) * m] for j in range(two_t)]
    sigma_out = [all_q[(two_t + j) * m : (two_t + j + 1) * m] for j in range(t)]
    all_anc_q = all_q[io_q:]
    all_synd_q = [q for reg in synd for q in reg]
    all_out_q = [q for reg in sigma_out for q in reg]

    compute_ops, copy_ops, used_anc, hist_q = _emit_delta_log_bm_on_pool(
        arith, synd, sigma_out, all_anc_q, t, packed, bounded_deg_t=bounded_deg_t
    )
    assert used_anc == bm_anc_w
    wrap_synd_ops: list[cirq.Operation] = []
    arith.emit_wrap_regs(wrap_synd_ops, synd)
    if wrap_synd_ops:
        compute_ops = wrap_synd_ops + compute_ops
    wrap_out_ops: list[cirq.Operation] = []
    arith.emit_wrap_regs(wrap_out_ops, sigma_out)
    if wrap_out_ops:
        copy_ops = wrap_out_ops + copy_ops + list(reversed(wrap_out_ops))
    cursor = io_q + bm_anc_w
    anc_q = bm_anc_w

    x_f, cx_f, ccx_f = _count_ops(compute_ops)
    x_c, cx_c, ccx_c = _count_ops(copy_ops)
    circuit = cirq.Circuit(compute_ops + copy_ops + list(reversed(compute_ops)))
    registers = {
        "synd": all_synd_q,
        "sigma_out": all_out_q,
        "anc": all_anc_q,
    }
    kmx_text = kmx.cirq_to_kmx(circuit, registers=registers)[0] if emit_kmx else None
    stats = DeltaLogBMStats(
        m=m,
        t=t,
        poly=poly,
        num_qubits=cursor,
        io_qubits=io_q,
        anc_qubits=anc_q,
        history_qubits=hist_q,
        x_count=2 * x_f + x_c,
        cx_count=2 * cx_f + cx_c,
        ccx_count=2 * ccx_f + ccx_c,
        t_count=0,
        packed=packed,
    )
    return CompiledDeltaLogBM(
        m=m,
        t=t,
        poly=poly,
        circuit=circuit,
        registers=registers,
        stats=stats,
        kmx_text=kmx_text,
    )


def _bm_phase_gate_counts(
    m: int, t: int, poly: int, packed: bool, wrap_io: bool = True, bounded_deg_t: bool = False
) -> tuple[int, int, int, int, int, int, int, int]:
    """Return `(x_f, cx_f, ccx_f, x_c, cx_c, ccx_c, anc_q, hist_q)` for delta-log BM."""
    arith = _GFArithEmitter(m, poly)
    q = cirq.LineQubit.range(4 * m + arith.inv_anc_w + 1 + m // 2)

    mul_ops: list[cirq.Operation] = []
    arith.emit_mul_xor(mul_ops, q[:m], q[m : 2 * m], q[2 * m : 3 * m])
    mx, mcx, mccx = _count_ops(mul_ops)

    sq_ops: list[cirq.Operation] = []
    arith.emit_sq_xor(sq_ops, q[:m], q[m : 2 * m])
    sqx, sqcx, sqccx = _count_ops(sq_ops)
    assert sqccx == 0

    div_ops: list[cirq.Operation] = []
    arith.emit_div_xor(
        div_ops, q[:m], q[m : 2 * m], q[2 * m : 3 * m], q[3 * m : 4 * m], q[4 * m : 4 * m + arith.inv_anc_w]
    )
    dx, dcx, dccx = _count_ops(div_ops)

    inv_clean_ops: list[cirq.Operation] = []
    arith.emit_inv_clean_xor(
        inv_clean_ops, q[:m], q[m : 2 * m], q[2 * m : 3 * m], q[4 * m : 4 * m + arith.inv_anc_w]
    )
    ix_c, icx_c, iccx_c = _count_ops(inv_clean_ops)

    cond_inv_ops: list[cirq.Operation] = []
    arith.emit_cond_inv_clean_xor(
        cond_inv_ops,
        q[4 * m + arith.inv_anc_w],
        q[:m],
        q[m : 2 * m],
        q[4 * m : 4 * m + arith.inv_anc_w],
        q[4 * m + arith.inv_anc_w + 1 :],
    )
    cix_c, cicx_c, ciccx_c = _count_ops(cond_inv_ops)

    if m == 12:
        cond_split_ops: list[cirq.Operation] = []
        arith.emit_cond_inv_clean_split_xor(
            cond_split_ops,
            q[4 * m + arith.inv_anc_w],
            q[:m],
            q[m : 2 * m],
            q[4 * m : 4 * m + arith.inv_anc_w],
        )
        csix_c, csicx_c, csiccx_c = _count_ops(cond_split_ops)
    else:
        csix_c = csicx_c = csiccx_c = 0

    zt_ops: list[cirq.Operation] = []
    cgt._emit_zero_test_xor(zt_ops, q[:m], q[m], q[m + 1 : 2 * m])
    zx, zcx, zccx = _count_ops(zt_ops)

    zt_pair_ops: list[cirq.Operation] = []
    cgt._emit_zero_test_pair(zt_pair_ops, q[:m], q[m], q[m + 1 : 2 * m], lambda: None)
    zpx, zpcx, zpccx = _count_ops(zt_pair_ops)

    two_t = 2 * t
    max_l = (two_t - 1) if packed else max(1, two_t - 2)
    len_bits = max(1, max_l.bit_length())
    drop_r2 = _bm_drop_r2_hist(m, arith.inv_anc_w, t, packed)
    drop_r3 = _bm_drop_r3_hist(m, arith.inv_anc_w, t, packed)
    drop_r4 = _bm_drop_r4_hist(m, arith.inv_anc_w, t, packed)
    drop_r5 = _bm_drop_r5_hist(m, arith.inv_anc_w, t, packed)
    drop_r6 = _bm_drop_r6_hist(m, arith.inv_anc_w, t, packed)
    drop_last = _bm_drop_last_hist(m, arith.inv_anc_w, t, packed)
    drop_scale_inv = _bm_drop_scale_inv(m, arith.inv_anc_w, t, packed)
    hist_q = (
        max(0, two_t - 3 - int(drop_r2) - int(drop_r3) - int(drop_r4) - int(drop_r5) - int(drop_r6) - int(drop_last)) * m
        + (two_t - 1)
    )
    r6_counts = (0, 0, 0)
    if drop_r6:
        r6_ops: list[cirq.Operation] = []
        r6_synd = [cirq.LineQubit.range(i * m, (i + 1) * m) for i in range(7)]
        r6_off = 7 * m
        r6_flags = cirq.LineQubit.range(r6_off, r6_off + 7)
        r6_off += 7
        r6_regs = [cirq.LineQubit.range(r6_off + i * m, r6_off + (i + 1) * m) for i in range(5)]
        r6_off += 5 * m
        r6_bits = cirq.LineQubit.range(r6_off, r6_off + 4)
        r6_off += 4
        r6_hscr = [cirq.LineQubit.range(r6_off + i * m, r6_off + (i + 1) * m) for i in range(22)]
        _emit_clear_r6_delta(
            r6_ops,
            arith,
            r6_synd,
            r6_flags,
            r6_regs[0],
            r6_regs[1],
            r6_regs[2],
            r6_regs[3],
            r6_regs[4],
            r6_bits[0],
            r6_bits[1],
            r6_bits[2],
            r6_bits[3],
            (r6_hscr[20] + r6_hscr[21])[: arith.inv_anc_w],
            r6_hscr[:20],
        )
        r6_counts = _count_ops(r6_ops)
    anc_q = _bm_anc_width(m, arith.inv_anc_w, t, packed)

    lq = cirq.LineQubit.range(len_bits)
    flag_q = cirq.LineQubit(len_bits)
    le_q = cirq.LineQubit(len_bits + 1)
    scr = cirq.LineQubit.range(len_bits + 2, len_bits + 2 + max(m, len_bits))

    le_cache: dict[tuple[int, int], tuple[int, int, int]] = {}
    le_pair_cache: dict[tuple[int, int], tuple[int, int, int]] = {}

    def le_cost(bound: int, w: int = len_bits) -> tuple[int, int, int]:
        key = (bound, w)
        if key not in le_cache:
            lo: list[cirq.Operation] = []
            _emit_le_const_xor(lo, lq[:w], bound, le_q, scr)
            le_cache[key] = _count_ops(lo)
        return le_cache[key]

    def le_pair_cost(bound: int, w: int = len_bits) -> tuple[int, int, int]:
        key = (bound, w)
        if key not in le_pair_cache:
            lo: list[cirq.Operation] = []
            _emit_le_const_pair(lo, lq[:w], bound, le_q, scr, lambda: None)
            le_pair_cache[key] = _count_ops(lo)
        return le_pair_cache[key]

    def stepper_seq_cost(
        seq: Sequence[int], xor_into: bool = True, w: int = len_bits
    ) -> tuple[int, int, int]:
        so: list[cirq.Operation] = []
        st = _UnaryStepper(so, lq[:w], scr[: max(0, w - 1)])
        for v in seq:
            if xor_into:
                st.xor_eq_into(v, le_q)
            else:
                _, inv_eq = st.step_to(v)
                if inv_eq:
                    so.append(cirq.X(le_q))
                    so.append(cirq.X(le_q))
        st.close()
        return _count_ops(so)

    # Step r = 0.
    x_f = zx + 3
    cx_f = 2 * m + zcx + 4
    ccx_f = zccx
    x_c = cx_c = ccx_c = 0

    for r in range(1, two_t - 1):
        w_r = min(len_bits, max(1, r.bit_length()))
        w_r1 = min(len_bits, max(1, (r + 1).bit_length()))
        if packed:
            if r == 1:
                x_f += sqx
                cx_f += m + sqcx
            else:
                k_max = min(r, t) if bounded_deg_t else r
                if k_max < r:
                    sx, scx, sccx = stepper_seq_cost(range(k_max), xor_into=True, w=w_r)
                    lx, lcx, lccx = le_cost(k_max - 1, w_r)
                    sx += lx + 1
                    scx += lcx
                    sccx += lccx
                else:
                    sx, scx, sccx = stepper_seq_cost(range(r + 1), xor_into=True, w=w_r)
                x_f += 1 + sx + k_max * mx
                cx_f += m + scx + k_max * mcx
                ccx_f += sccx + (k_max - 1) * (2 * m) + k_max * mccx
        else:
            if r == 1:
                x_f += sqx
                cx_f += m + sqcx
            else:
                k_max = min(r, t) if bounded_deg_t else r
                x_f += k_max * mx
                cx_f += m + k_max * mcx
                ccx_f += k_max * mccx

        lpx, lpcx, lpccx = le_pair_cost(r // 2, w_r)
        x_f += zpx + 2 + lpx
        cx_f += zpcx + lpcx
        ccx_f += zpccx + lpccx + 1

        # 2 divs (scale) + clean inversion / conditional inversion into inv_reg.
        x_f += 2 * dx
        cx_f += 2 * dcx
        ccx_f += 2 * dccx
        if (not packed) or (r > 1):
            if not drop_scale_inv:
                x_f += 2 * ix_c
                cx_f += 2 * icx_c + 2 * (2 * m)
                ccx_f += 2 * iccx_c + 2 * m
            else:
                use_split_r = (r == two_t - 2) and drop_last and (m == 12)
                ci_x, ci_cx, ci_ccx = (csix_c, csicx_c, csiccx_c) if use_split_r else (cix_c, cicx_c, ciccx_c)
                x_f += 2 * (ci_x + 2)
                cx_f += 2 * ci_cx
                ccx_f += 2 * (ci_ccx + m)

        if packed:
            half = (r + 1) // 2
            inline_step = (
                (r == 3 and drop_r3)
                or (r == 4 and drop_r4)
                or (r == 5 and drop_r5)
                or (r == 6 and drop_r6)
            )
            drop_last_step = (r == two_t - 2) and drop_last
            no_h_step = inline_step or drop_last_step
            if drop_last_step:
                dl_ops: list[cirq.Operation] = []
                eq_scr_c = scr[: max(0, w_r - 2)]
                for j in range(1, half + 1):
                    _emit_eq_const_xor(dl_ops, lq[:w_r], j - 1, le_q, eq_scr_c)
                    if j >= 2:
                        _emit_eq_const_xor(dl_ops, lq[:w_r], r + 2 - j, flag_q, eq_scr_c)
                if half > 1:
                    _emit_le_const_xor(dl_ops, lq[:w_r], r + 1 - half, flag_q, scr)
                st_6b = _UnaryStepper(dl_ops, lq[:w_r], scr[: max(0, w_r - 1)])
                for v_s in range(half - 1, -1, -1):
                    _, inv_eq = st_6b.step_to(v_s)
                    if inv_eq:
                        dl_ops.append(cirq.X(le_q))
                        dl_ops.append(cirq.X(le_q))
                st_6b.close()
                slx, slcx, slccx = _count_ops(dl_ops)
                srx = srcx = srccx = 0
                l2x = l2cx = l2ccx = 0
            else:
                gt_mode = _best_gt_clear_mode(r, w_r)
                # 6a+6b fused UnaryStepper (ascending 0..half-1, optional gt_jp clear, descending half-1..0).
                sl_ops: list[cirq.Operation] = []
                st_lu = _UnaryStepper(sl_ops, lq[:w_r], scr[: max(0, w_r - 1)])
                for v_s in range(half):
                    st_lu.xor_eq_into(v_s, le_q)
                if gt_mode == "step_l":
                    sl_ops.append(cirq.CX(le_q, flag_q))
                    for v_gt in range(half, r + 2 - half):
                        st_lu.xor_eq_into(v_gt, flag_q)
                for v_s in range(half - 1, -1, -1):
                    _, inv_eq = st_lu.step_to(v_s)
                    if inv_eq:
                        sl_ops.append(cirq.X(le_q))
                        sl_ops.append(cirq.X(le_q))
                st_lu.close()
                slx, slcx, slccx = _count_ops(sl_ops)
                sr_ops: list[cirq.Operation] = []
                st_ru = _UnaryStepper(sr_ops, lq[:w_r], scr[: max(0, w_r - 1)])
                for j in range(2, half + 1):
                    st_ru.xor_eq_into(r + 2 - j, flag_q)
                if gt_mode == "step_r":
                    sr_ops.append(cirq.CX(le_q, flag_q))
                    for v_gt in range(r + 1 - half, half - 1, -1):
                        st_ru.xor_eq_into(v_gt, flag_q)
                st_ru.close()
                srx, srcx, srccx = _count_ops(sr_ops)
                l2x, l2cx, l2ccx = (
                    le_cost(r + 1 - half, w_r) if gt_mode == "le_const" else (0, 0, 0)
                )
            gt_init_x = 1 if half > 1 else 0
            # 6a gate totals (r=1 uses Step 5 CXs; r>1 uses b0_old & flag_r == 0 -> 2m+2 CCX at j=1).
            if r == 1:
                x_f += 2 + slx + srx + gt_init_x + l2x
                cx_f += 3 + slcx + srcx + l2cx
                ccx_f += slccx + srccx + m + l2ccx
            else:
                odd_c2_save = (2 + m) if (r % 2 == 1 and half >= 2) else 0
                n_gen_6a = half - 1
                x_f += 2 + slx + srx + n_gen_6a * (2 * mx) + gt_init_x + l2x
                cx_f += 3 + slcx + srcx + n_gen_6a * (2 * mcx + 2 * m) + l2cx
                ccx_f += (
                    slccx + srccx + 2 + 2 * m + n_gen_6a * (4 + 3 * m + 2 * mccx)
                    + l2ccx - odd_c2_save
                )
            # 6b descending pass: j>=2 general mirror; j==1 has L==0 -> (u=1, v=0); odd r 0-CCX pre-load;
            # step_l clears le_j via CX(eq_q, le_j) at 0 CCX; r=1 uses CX(flag_1, in_c3).
            n6b_gen = half - 1
            odd_r = r % 2 == 1
            x_f += n6b_gen * (2 * mx)
            use_su = (half > 1) and not no_h_step
            su_cx = (5 * m if odd_r else 4 * m) if use_su else (n6b_gen * 4 * m if (half > 1 and no_h_step) else 0)
            su_ccx = (half * m if odd_r else (half + 1) * m) if use_su else (n6b_gen * 2 * m if (half > 1 and no_h_step) else 0)
            cx_f += (
                n6b_gen * (2 * mcx + 4 * m) + 1 + (1 if odd_r else 0) + half + (1 if r == 1 else 0)
                + su_cx
            )
            ccx_f += (
                (0 if odd_r else 1) + (0 if r == 1 else half) + n6b_gen * (2 * mccx + 2 * m) + m
                + su_ccx
            )
            if r % 2 == 0:
                x_f += 2 * mx
                cx_f += 2 * mcx + 2 * m
                ccx_f += 2 * mccx + m
        else:
            cx_f += 1
            nj = r + 1
            x_f += nj * (2 * mx)
            cx_f += nj * (2 * mcx + m + 2 * m)
            ccx_f += nj * (2 * mccx + 2 * m)

        # CSWAP(flag, delta, b_scalar) + at r=1 / eligible r=2 clean delta clear.
        cx_f += 2 * m
        ccx_f += m
        if r == 1:
            x_f += sqx
            cx_f += sqcx + m + 1
            ccx_f += m
        elif r == 2 and drop_r2:
            x_f += 2 * sqx + 2 + dx
            cx_f += 2 * sqcx + 3 * m + 4 + dcx
            ccx_f += 5 * m + 3 + dccx
        elif r == 3 and drop_r3:
            x_f += 10 + 12 * sqx + 2 * mx + dx
            cx_f += 4 + 3 * m + 12 * sqcx + 2 * mcx + dcx
            ccx_f += 11 + 12 * m + 2 * mccx + dccx
        elif r == 4 and drop_r4:
            x_f += 30 + 20 * sqx + 4 * mx + dx
            cx_f += 12 + 8 * m + 20 * sqcx + 4 * mcx + dcx
            ccx_f += 33 + 17 * m + 4 * mccx + dccx
        elif r == 5 and drop_r5:
            x_f += 34 + 110 * sqx + 56 * mx + dx
            cx_f += 4 + 2 * m + 110 * sqcx + 56 * mcx + dcx
            ccx_f += 51 + 37 * m + 56 * mccx + dccx
        elif r == 6 and drop_r6:
            x_f += r6_counts[0]
            cx_f += r6_counts[1]
            ccx_f += r6_counts[2]

        if packed or r < two_t - 2:
            rf_ops: list[cirq.Operation] = []
            _emit_cond_reflect_l(rf_ops, flag_q, lq[:w_r1], r, scr)
            rx, rcx, rccx = _count_ops(rf_ops)
            x_f += rx
            cx_f += rcx
            ccx_f += rccx

    r_last = two_t - 1
    if packed:
        if r_last == 1:
            x_f += sqx + dx
            cx_f += m + sqcx + dcx
            ccx_f += dccx
        else:
            k_last = min(r_last, t) if bounded_deg_t else r_last
            if k_last < r_last:
                sx, scx, sccx = stepper_seq_cost(range(k_last), xor_into=True)
                lx, lcx, lccx = le_cost(k_last - 1)
                sx += lx + 1
                scx += lcx
                sccx += lccx
            else:
                sx, scx, sccx = stepper_seq_cost(range(r_last + 1), xor_into=True)
            x_f += 1 + sx + k_last * mx
            cx_f += m + scx + k_last * mcx
            ccx_f += sccx + (k_last - 1) * (2 * m) + k_last * mccx
            if drop_last and drop_scale_inv:
                x_f += 2 * ix_c + 2 * mx
                cx_f += 2 * icx_c + 2 * mcx + 3 * m
                ccx_f += 2 * iccx_c + 2 * mccx
            else:
                x_f += dx
                cx_f += dcx
                ccx_f += dccx

        clx, clcx, clccx = stepper_seq_cost(range(t), xor_into=True)
        crx, crcx, crccx = stepper_seq_cost([two_t - j + 1 for j in range(2, t + 1)], xor_into=True)
        ltx, ltcx, ltccx = le_cost(t - 1)
        lrx, lrcx, lrccx = le_cost(t)
        x_c += 2 + clx + crx + (t - 1) * mx + ltx + 1 + lrx
        cx_c += clcx + crcx + (t - 1) * mcx + ltcx + lrcx
        ccx_c += clccx + crccx + t * m + m + (t - 1) * (2 * m + mccx) + ltccx + lrccx
    else:
        if r_last == 1:
            x_f += sqx + t * mx + dx
            cx_f += m + sqcx + t * mcx + dcx
            ccx_f += t * mccx + dccx
        else:
            k_last = min(r_last, t) if bounded_deg_t else r_last
            n_last_muls = k_last + t
            x_f += n_last_muls * mx + dx
            cx_f += m + n_last_muls * mcx + dcx
            ccx_f += n_last_muls * mccx + dccx
        cx_c = t * m

    if wrap_io and arith.phi_cx:
        cx_f += 2 * t * arith.phi_cx
        cx_c += 2 * t * arith.phi_cx

    return x_f, cx_f, ccx_f, x_c, cx_c, ccx_c, anc_q, hist_q


def exact_delta_log_bm_stats(
    m: int, t: int, poly: int | None = None, packed: bool = True, bounded_deg_t: bool = False
) -> DeltaLogBMStats:
    """Compute exact gate & qubit counts matching `compile_delta_log_bm` in O(t^2) light ops."""
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if poly is None:
        poly = DEFAULT_PRIMITIVE_POLYS[m]
    io_q = (2 * t + t) * m
    x_f, cx_f, ccx_f, x_c, cx_c, ccx_c, anc_q, hist_q = _bm_phase_gate_counts(
        m, t, poly, packed, bounded_deg_t=bounded_deg_t
    )
    return DeltaLogBMStats(
        m=m,
        t=t,
        poly=poly,
        num_qubits=io_q + anc_q,
        io_qubits=io_q,
        anc_qubits=anc_q,
        history_qubits=hist_q,
        x_count=2 * x_f + x_c,
        cx_count=2 * cx_f + cx_c,
        ccx_count=2 * ccx_f + ccx_c,
        t_count=0,
        packed=packed,
    )


def simulate_delta_log_bm_bitsliced(
    compiled: CompiledDeltaLogBM,
    syndromes: Sequence[Sequence[int]],
    out_seed: Sequence[Sequence[int]] | None = None,
) -> tuple[list[list[int]], bool]:
    """Run vectorized 64-bit bit-sliced verification across `syndromes`.

    Returns `(got_sigma_out_1_to_t, all_inputs_preserved_and_ancillas_clean)`.
    """
    n_cases = len(syndromes)
    m = compiled.m
    t = compiled.t
    two_t = 2 * t
    if n_cases == 0:
        return [], True
    if out_seed is None:
        out_seed = [[0] * t for _ in range(n_cases)]

    num_q = compiled.stats.num_qubits
    n_words = (n_cases + 63) // 64
    init = np.zeros((num_q, n_words), dtype=np.uint64)

    for idx, synd in enumerate(syndromes):
        w = idx >> 6
        bit = np.uint64(1) << np.uint64(idx & 63)
        for s_i in range(two_t):
            val = int(synd[s_i])
            base = s_i * m
            for b in range(m):
                if (val >> b) & 1:
                    init[base + b, w] |= bit
        seed = out_seed[idx]
        out_base = two_t * m
        for j in range(t):
            val = int(seed[j])
            base = out_base + j * m
            for b in range(m):
                if (val >> b) & 1:
                    init[base + b, w] |= bit

    end = g12.simulate_circuit_bitsliced(compiled.circuit, init)

    rem = n_cases & 63
    if rem:
        valid_mask = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)
        end[:, -1] &= valid_mask

    synd_q = two_t * m
    io_q = (two_t + t) * m
    synd_ok = bool(np.array_equal(end[:synd_q], init[:synd_q]))
    anc_ok = bool(np.all(end[io_q:] == 0))

    got: list[list[int]] = []
    for idx in range(n_cases):
        w = idx >> 6
        sh = np.uint64(idx & 63)
        row: list[int] = []
        for j in range(t):
            val = 0
            base = synd_q + j * m
            for b in range(m):
                if (end[base + b, w] >> sh) & np.uint64(1):
                    val |= 1 << b
            row.append(val)
        got.append(row)
    return got, synd_ok and anc_ok


def _slot_selector_pool_width(t: int, assume_cnt_lt_t: bool = True) -> int:
    """Exact ancilla count consumed by `cgt._emit_slot_selectors` for `t` slots."""
    nbits = t.bit_length()
    if assume_cnt_lt_t:
        return max(2, 2 * (t - 1), max(0, nbits - 2))
    pidx = 0
    cur = {0}
    for b in range(nbits - 1, -1, -1):
        step = 1 << b
        nxt: set[int] = set()
        for lo in cur:
            if lo < t and lo + step < t:
                pidx += 2
                nxt.add(lo)
                nxt.add(lo + step)
            elif lo < t:
                pidx += 1
                nxt.add(lo)
        cur = nxt
    return max(2, pidx, max(0, nbits - 2))


def _cf_anc_width(m: int, inv_anc_w: int, t: int) -> int:
    """Exact clean ancilla pool width needed by streaming Chien + direct compacted Forney."""
    odd_n = (t + 1) // 2
    need_x2 = 1 if odd_n >= 2 else 0
    hbuf_n = max(0, t - 2)
    sbuf_n = max(0, odd_n - 2)
    pass1_pool = max(0, m - 2) + 1 + t
    pass2_pool = 4 * m + 1 + need_x2 * m + (hbuf_n + sbuf_n) * m + inv_anc_w
    return t * m + t * m + (t + 1) + max(pass1_pool, pass2_pool)


def _emit_streaming_chien_forney(
    arith: _GFArithEmitter,
    synd: list[list[cirq.Qid]],
    sigma_buf: list[list[cirq.Qid]],
    loc_out: list[list[cirq.Qid]],
    mag_out: list[list[cirq.Qid]],
    cf_pool: list[cirq.Qid],
    t: int,
) -> list[cirq.Operation]:
    """Emit streaming Chien search + direct-XOR compacted Forney (`0` hit[n] qubits, `0` Pass-3 scatter).

    Uses an in-place one-hot slot cursor `eq_q[0..t]` (`t+1` qubits) instead of a binary counter +
    `t-1`-CCX demux tree, halving Pass-1 selector+increment overhead and driving Pass-2 `active_q`
    at `0` CCX cost. Leaves `synd`, `sigma_buf`, and every qubit in `cf_pool` strictly restored.
    """
    m = arith.m
    poly = arith.poly
    gf = rs.GF2m(m, poly)
    n = gf.size - 1
    odd_coeffs = [sigma_buf[j - 1] for j in range(1, t + 1, 2)]
    need_x2 = 1 if len(odd_coeffs) >= 2 else 0
    hbuf_n = max(0, t - 2)
    sbuf_n = max(0, len(odd_coeffs) - 2)

    off = 0

    def take(k: int) -> list[cirq.Qid]:
        nonlocal off
        qs = cf_pool[off : off + k]
        assert len(qs) == k
        off += k
        return qs

    omega_q = [take(m) for _ in range(t)]
    roots_q = [take(m) for _ in range(t)]
    eq_q = take(t + 1)
    shared = cf_pool[off:]

    # Pass 1 sub-slices of `shared` (sum in-place into `sigma_cur[0]`; no `eval_q` needed).
    zero_scr = shared[: max(0, m - 2)]
    hit_q = shared[max(0, m - 2)]
    sel_pool = shared[max(0, m - 2) + 1 :]
    assert len(sel_pool) >= t

    # Pass 2 sub-slices of `shared` (100% disjoint in time from Pass 1).
    p2 = 0

    def take_p2(k: int) -> list[cirq.Qid]:
        nonlocal p2
        qs = shared[p2 : p2 + k]
        assert len(qs) == k
        p2 += k
        return qs

    num_q = take_p2(m)
    den_q = take_p2(m)
    dinv_q = take_p2(m)
    num_masked_q = take_p2(m)
    active_q = take_p2(1)[0]
    x2_q = take_p2(m) if need_x2 else []
    hbuf_q = [take_p2(m) for _ in range(hbuf_n)]
    sbuf_q = [take_p2(m) for _ in range(sbuf_n)]
    ianc_q = take_p2(arith.inv_anc_w)

    sq_cols = (
        list(arith.tower_spec.sq_cols)
        if arith.tower_spec is not None
        else [gf.mul(1 << b, 1 << b) for b in range(m)]
    )

    # Pass 1: Streaming Chien evaluation + 1-hot cursor packing into `roots_q` + `eq_q`.
    # Unwrapping `sigma_buf` back to standard GF(2^12)[poly] for Pass 1 lets low-degree
    # j < 12 steppers use 3*j sparse shift-register CNOTs (`1,038` vs `1,191` CNOTs/step).
    use_poly_chien = arith.tower_spec is not None
    step_plans = [
        cgt._compile_gf_alpha_inv_pow_plan(m, poly, j)
        if (use_poly_chien or not arith.in_tower12)
        else cgt._compile_tower12_alpha_inv_pow_plan(poly, j)
        for j in range(1, t + 1)
    ]
    pack_core_ops: list[cirq.Operation] = [cirq.X(eq_q[0])]
    if arith.tower_spec is not None:
        phi_inv_cols = list(arith.tower_spec.phi_inv_cols)
        for reg in sigma_buf:
            cgt.emit_linear_inplace_cnot(pack_core_ops, list(reg), phi_inv_cols)
    sigma_cur = [list(reg) for reg in sigma_buf]
    for i in range(n):
        x_inv_poly = gf.pow(2, n - i) if i > 0 else 1
        x_inv = (
            arith.tower_spec.apply_phi(x_inv_poly)
            if arith.tower_spec is not None
            else x_inv_poly
        )
        eval_ops = [
            cirq.CNOT(reg[b], sigma_cur[0][b]) for reg in sigma_cur[1:] for b in range(m)
        ]
        pack_core_ops.extend(eval_ops)
        pack_core_ops.append(cirq.X(sigma_cur[0][0]))

        def _on_hit(pos_i: int = i, inv_val: int = x_inv) -> None:
            if pos_i == 0:
                for b in range(m):
                    if (inv_val >> b) & 1:
                        pack_core_ops.append(cirq.CNOT(hit_q, roots_q[0][b]))
                pack_core_ops.append(cirq.CNOT(hit_q, eq_q[0]))
                pack_core_ops.append(cirq.CNOT(hit_q, eq_q[1]))
            else:
                t_cur = min(t, pos_i + 1)
                sel_q = sel_pool[:t_cur]
                for s in range(t_cur):
                    pack_core_ops.append(cirq.CCX(hit_q, eq_q[s], sel_q[s]))
                for s in range(t_cur):
                    for b in range(m):
                        if (inv_val >> b) & 1:
                            pack_core_ops.append(cirq.CNOT(sel_q[s], roots_q[s][b]))
                for s in range(t_cur):
                    pack_core_ops.append(cirq.CNOT(sel_q[s], eq_q[s]))
                    pack_core_ops.append(cirq.CNOT(sel_q[s], eq_q[s + 1]))
                for s in range(t_cur):
                    pack_core_ops.append(cirq.CCX(hit_q, eq_q[s + 1], sel_q[s]))

        cgt._emit_zero_test_pair(pack_core_ops, sigma_cur[0], hit_q, zero_scr, _on_hit)
        pack_core_ops.append(cirq.X(sigma_cur[0][0]))
        pack_core_ops.extend(reversed(eval_ops))
        for j, reg in enumerate(sigma_cur):
            plan_ops, plan_perm = step_plans[j]
            for c_bit, d_bit in plan_ops:
                pack_core_ops.append(cirq.CNOT(reg[c_bit], reg[d_bit]))
            sigma_cur[j] = [reg[p_i] for p_i in plan_perm]
    for j, reg in enumerate(sigma_cur, start=1):
        cgt._emit_wire_permutation(pack_core_ops, reg, sigma_buf[j - 1])
    if arith.tower_spec is not None:
        phi_cols = list(arith.tower_spec.phi_cols)
        for reg in sigma_buf:
            cgt.emit_linear_inplace_cnot(pack_core_ops, list(reg), phi_cols)

    # XOR found roots cleanly into `loc_out` (preserving arbitrary `loc_out` seed).
    copy_loc_ops: list[cirq.Operation] = []
    for s in range(t):
        _emit_xor_reg(copy_loc_ops, roots_q[s], loc_out[s])

    # Compute Omega(x) = S(x) * sigma(x) mod x^t (sigma[0] = 1 implicit -> pure CNOT for i=0).
    omega_ops: list[cirq.Operation] = []
    for k in range(t):
        _emit_xor_reg(omega_ops, synd[k], omega_q[k])
    for i in range(1, t):
        for j in range(t - i):
            arith.emit_mul_xor(omega_ops, sigma_buf[i - 1], synd[j], omega_q[i + j])

    # Pass 2: Evaluate Omega(r)/sigma'(r) ONLY on t slots, gated by active_q=(s < cnt) via eq_q.
    pass2_ops: list[cirq.Operation] = [cirq.X(active_q)]
    for s in range(t):
        pass2_ops.append(cirq.CNOT(eq_q[s], active_q))
        slot_fwd: list[cirq.Operation] = []
        cgt._emit_poly_horner_xor(
            slot_fwd, omega_q, roots_q[s], num_q, hbuf_q, m, poly, mul_fn=arith.emit_mul_xor
        )
        if need_x2:
            cgt.emit_linear_xor(slot_fwd, roots_q[s], x2_q, sq_cols)
            cgt._emit_poly_horner_xor(
                slot_fwd, odd_coeffs, x2_q, den_q, sbuf_q, m, poly, mul_fn=arith.emit_mul_xor
            )
        else:
            cgt._emit_poly_horner_xor(slot_fwd, odd_coeffs, [], den_q, [], m, poly)
        _emit_cond_xor_reg(slot_fwd, active_q, num_q, num_masked_q)
        arith.emit_inv_fwd(slot_fwd, den_q, dinv_q, ianc_q)

        pass2_ops.extend(slot_fwd)
        arith.emit_mul_xor(pass2_ops, num_masked_q, dinv_q, mag_out[s])
        pass2_ops.extend(reversed(slot_fwd))
    pass2_ops.append(cirq.CNOT(eq_q[t], active_q))

    return (
        pack_core_ops
        + copy_loc_ops
        + omega_ops
        + pass2_ops
        + list(reversed(omega_ops))
        + list(reversed(pack_core_ops))
    )


def compile_dqi_decoder(
    m: int,
    t: int,
    poly: int | None = None,
    emit_kmx: bool = False,
    packed: bool = True,
    reuse_bm_anc: bool = True,
    bounded_deg_t: bool = True,
) -> CompiledDqiDecoder:
    """Compile unified pure-quantum DQI RS decoder (`|synd, loc_out, mag_out, 0> -> |synd, loc^roots, mag^mags, 0>`).

    Wires `compile_delta_log_bm` directly into streaming Chien search + zero-Pass-3
    direct-XOR compacted Forney over `{X, CX, CCX}` (`T = 0`, zero `hit[n]` qubits).
      - `reuse_bm_anc=True` (optimal for `Q^2 * T`): uncomputes BM ancillas before Stage 3+4
        so Streaming Chien + Forney reuse the same pool (`Q = 3,901` on `GF(2^12), t=35`), then
        uncomputes `sigma_buf`.
      - `reuse_bm_anc=False` (optimal for `Q * T`): runs BM once keeping BM ancillas live
        through Stage 3+4, cutting total Toffolis by `-key_eq_ccx`.
    """
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if poly is None:
        if m not in DEFAULT_PRIMITIVE_POLYS:
            raise ValueError(f"No default poly for m={m}")
        poly = DEFAULT_PRIMITIVE_POLYS[m]

    arith = _GFArithEmitter(m, poly)
    n = (1 << m) - 1
    two_t = 2 * t
    bm_anc_w = _bm_anc_width(m, arith.inv_anc_w, t, packed)
    cf_anc_w = _cf_anc_width(m, arith.inv_anc_w, t)

    io_q = (two_t + 2 * t) * m
    sigma_w = t * m
    pool_w = max(bm_anc_w, cf_anc_w) if reuse_bm_anc else (bm_anc_w + cf_anc_w)
    anc_q = sigma_w + pool_w

    all_q = cirq.LineQubit.range(io_q + anc_q)
    synd = [all_q[j * m : (j + 1) * m] for j in range(two_t)]
    loc_out = [all_q[(two_t + s) * m : (two_t + s + 1) * m] for s in range(t)]
    mag_out = [all_q[(two_t + t + s) * m : (two_t + t + s + 1) * m] for s in range(t)]
    sigma_buf = [all_q[io_q + j * m : io_q + (j + 1) * m] for j in range(t)]
    work_pool = all_q[io_q + sigma_w :]

    bm_compute_ops, bm_copy_ops, used_bm, _ = _emit_delta_log_bm_on_pool(
        arith, synd, sigma_buf, work_pool[:bm_anc_w], t, packed, bounded_deg_t=bounded_deg_t
    )
    assert used_bm == bm_anc_w
    bm_unitary = bm_compute_ops + bm_copy_ops + list(reversed(bm_compute_ops))

    cf_pool = work_pool[:cf_anc_w] if reuse_bm_anc else work_pool[bm_anc_w : bm_anc_w + cf_anc_w]
    cf_ops = _emit_streaming_chien_forney(
        arith,
        synd,
        sigma_buf,
        loc_out,
        mag_out,
        cf_pool,
        t,
    )

    if reuse_bm_anc:
        all_ops = bm_unitary + cf_ops + bm_unitary
        key_eq_ccx = 2 * _count_ops(bm_unitary)[2]
    else:
        all_ops = (
            bm_compute_ops
            + bm_copy_ops
            + cf_ops
            + list(reversed(bm_copy_ops))
            + list(reversed(bm_compute_ops))
        )
        key_eq_ccx = 2 * (_count_ops(bm_compute_ops)[2] + _count_ops(bm_copy_ops)[2])

    entry_ops: list[cirq.Operation] = []
    arith.emit_wrap_regs(entry_ops, [*synd, *loc_out, *mag_out])
    if entry_ops:
        all_ops = entry_ops + all_ops + list(reversed(entry_ops))
    x_c, cx_c, ccx_c = _count_ops(all_ops)
    cf_ccx = _count_ops(cf_ops)[2]
    circuit = cirq.Circuit(all_ops)
    registers = {
        "synd": [q for reg in synd for q in reg],
        "loc_out": [q for reg in loc_out for q in reg],
        "mag_out": [q for reg in mag_out for q in reg],
        "anc": all_q[io_q:],
    }
    kmx_text = kmx.cirq_to_kmx(circuit, registers=registers)[0] if emit_kmx else None
    stats = DqiDecoderStats(
        m=m,
        t=t,
        n=n,
        poly=poly,
        num_qubits=io_q + anc_q,
        io_qubits=io_q,
        anc_qubits=anc_q,
        bm_anc_qubits=bm_anc_w,
        cf_anc_qubits=cf_anc_w,
        x_count=x_c,
        cx_count=cx_c,
        ccx_count=ccx_c,
        key_eq_ccx=key_eq_ccx,
        chien_forney_ccx=cf_ccx,
        t_count=0,
        packed=packed,
        reuse_bm_anc=reuse_bm_anc,
    )
    return CompiledDqiDecoder(
        m=m,
        t=t,
        n=n,
        poly=poly,
        circuit=circuit,
        registers=registers,
        stats=stats,
        kmx_text=kmx_text,
    )


def exact_dqi_decoder_stats(
    m: int,
    t: int,
    poly: int | None = None,
    packed: bool = True,
    reuse_bm_anc: bool = True,
    bounded_deg_t: bool = True,
) -> DqiDecoderStats:
    """Compute exact gate & qubit counts matching `compile_dqi_decoder` in O(n + t^2) light ops."""
    if t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if poly is None:
        if m not in DEFAULT_PRIMITIVE_POLYS:
            raise ValueError(f"No default poly for m={m}")
        poly = DEFAULT_PRIMITIVE_POLYS[m]

    x_f, cx_f, ccx_f, x_c, cx_c, ccx_c, bm_anc_w, _ = _bm_phase_gate_counts(
        m, t, poly, packed, wrap_io=False, bounded_deg_t=bounded_deg_t
    )
    arith = _GFArithEmitter(m, poly)
    n = (1 << m) - 1
    two_t = 2 * t
    cf_anc_w = _cf_anc_width(m, arith.inv_anc_w, t)
    io_q = (two_t + 2 * t) * m
    anc_q = t * m + (max(bm_anc_w, cf_anc_w) if reuse_bm_anc else (bm_anc_w + cf_anc_w))

    q = cirq.LineQubit.range(4 * m + arith.inv_anc_w)
    mul_ops: list[cirq.Operation] = []
    arith.emit_mul_xor(mul_ops, q[:m], q[m : 2 * m], q[2 * m : 3 * m])
    mx, mcx, mccx = _count_ops(mul_ops)

    sq_ops: list[cirq.Operation] = []
    arith.emit_sq_xor(sq_ops, q[:m], q[m : 2 * m])
    sqx, sqcx, sqccx = _count_ops(sq_ops)
    assert sqccx == 0

    inv_ops: list[cirq.Operation] = []
    arith.emit_inv_fwd(inv_ops, q[:m], q[m : 2 * m], q[2 * m : 2 * m + arith.inv_anc_w])
    ix, icx, iccx = _count_ops(inv_ops)

    gf = rs.GF2m(m, poly)
    sq_cols = (
        list(arith.tower_spec.sq_cols)
        if arith.tower_spec is not None
        else [gf.mul(1 << b, 1 << b) for b in range(m)]
    )
    sq_ops: list[cirq.Operation] = []
    cgt.emit_linear_xor(sq_ops, q[:m], q[m : 2 * m], sq_cols)
    sqx, sqcx, sqccx = _count_ops(sq_ops)

    # Pass 1 exact gate counts over n steps (pack_core_ops single pass).
    use_poly_chien = arith.tower_spec is not None
    step_plans = [
        cgt._compile_gf_alpha_inv_pow_plan(m, poly, j)
        if (use_poly_chien or not arith.in_tower12)
        else cgt._compile_tower12_alpha_inv_pow_plan(poly, j)
        for j in range(1, t + 1)
    ]
    step_cnot_per_i = sum(len(ops_j) for ops_j, _ in step_plans)
    sigma_dummy = [cirq.LineQubit.range(j * m, (j + 1) * m) for j in range(t)]
    perm_ops: list[cirq.Operation] = []
    for j, reg in enumerate(sigma_dummy, start=1):
        pow_perm = _perm_pow(step_plans[j - 1][1], n)
        cgt._emit_wire_permutation(perm_ops, [reg[p_i] for p_i in pow_perm], reg)
    _, perm_cx, _ = _count_ops(perm_ops)

    wrap_pass1_cx = t * (arith.phi_inv_cx + arith.phi_cx) if arith.tower_spec is not None else 0
    pack_x = 1 + n * (2 + 2 * m)
    pack_cx = n * (2 * (t - 1) * m + step_cnot_per_i) + perm_cx + wrap_pass1_cx
    pack_ccx = n * (2 * m - 2)
    for i in range(n):
        x_inv_poly = gf.pow(2, n - i) if i > 0 else 1
        x_inv = (
            arith.tower_spec.apply_phi(x_inv_poly)
            if arith.tower_spec is not None
            else x_inv_poly
        )
        inv_bc = x_inv.bit_count()
        if i == 0:
            pack_cx += inv_bc + 2
        else:
            t_cur = min(t, i + 1)
            pack_cx += t_cur * (inv_bc + 2)
            pack_ccx += 2 * t_cur

    # Total pack_core_ops + reversed(pack_core_ops) = 2 * pack_*, plus copy_loc_ops (t * m CX).
    cf_x = 2 * pack_x
    cf_cx = 2 * pack_cx + t * m
    cf_ccx = 2 * pack_ccx

    # Omega + reversed(Omega).
    n_omega_muls = t * (t - 1) // 2
    cf_x += 2 * n_omega_muls * mx
    cf_cx += 2 * (t * m + n_omega_muls * mcx)
    cf_ccx += 2 * n_omega_muls * mccx

    # Pass 2: t slots direct-XOR Forney gated via 1-hot eq_q.
    odd_n = (t + 1) // 2
    need_x2 = 1 if odd_n >= 2 else 0
    num_muls = max(0, t - 1)
    num_cxs = m if t == 1 else (t - 1) * m
    den_muls = max(0, odd_n - 1)
    den_cxs = m if odd_n == 1 else (odd_n - 1) * m

    slot_fwd_x = num_muls * mx + (sqx + den_muls * mx if need_x2 else den_muls * mx) + ix
    slot_fwd_cx = (
        num_muls * mcx + num_cxs
        + (sqcx + den_muls * mcx + den_cxs if need_x2 else den_cxs)
        + icx
    )
    slot_fwd_ccx = num_muls * mccx + ((sqccx + den_muls * mccx) if need_x2 else 0) + m + iccx

    cf_x += t * (2 * slot_fwd_x + mx) + 1
    cf_cx += t * (2 * slot_fwd_cx + mcx) + (t + 1)
    cf_ccx += t * (2 * slot_fwd_ccx + mccx)

    if reuse_bm_anc:
        key_eq_x = 2 * (2 * x_f + x_c)
        key_eq_cx = 2 * (2 * cx_f + cx_c)
        key_eq_ccx = 2 * (2 * ccx_f + ccx_c)
    else:
        key_eq_x = 2 * (x_f + x_c)
        key_eq_cx = 2 * (cx_f + cx_c)
        key_eq_ccx = 2 * (ccx_f + ccx_c)

    return DqiDecoderStats(
        m=m,
        t=t,
        n=n,
        poly=poly,
        num_qubits=io_q + anc_q,
        io_qubits=io_q,
        anc_qubits=anc_q,
        bm_anc_qubits=bm_anc_w,
        cf_anc_qubits=cf_anc_w,
        x_count=key_eq_x + cf_x,
        cx_count=key_eq_cx + cf_cx + (2 * 4 * t * arith.phi_cx),
        ccx_count=key_eq_ccx + cf_ccx,
        key_eq_ccx=key_eq_ccx,
        chien_forney_ccx=cf_ccx,
        t_count=0,
        packed=packed,
        reuse_bm_anc=reuse_bm_anc,
    )


def simulate_dqi_decoder_bitsliced(
    compiled: CompiledDqiDecoder,
    syndromes: Sequence[Sequence[int]],
    loc_seed: Sequence[Sequence[int]] | None = None,
    mag_seed: Sequence[Sequence[int]] | None = None,
) -> tuple[list[list[int]], list[list[int]], bool]:
    """Run vectorized 64-bit bit-sliced verification for `CompiledDqiDecoder`.

    Returns `(got_loc_out, got_mag_out, all_synd_preserved_and_ancillas_clean)`.
    """
    n_cases = len(syndromes)
    m = compiled.m
    t = compiled.t
    two_t = 2 * t
    if n_cases == 0:
        return [], [], True
    if loc_seed is None:
        loc_seed = [[0] * t for _ in range(n_cases)]
    if mag_seed is None:
        mag_seed = [[0] * t for _ in range(n_cases)]

    num_q = compiled.stats.num_qubits
    n_words = (n_cases + 63) // 64
    init = np.zeros((num_q, n_words), dtype=np.uint64)

    for idx, synd in enumerate(syndromes):
        w = idx >> 6
        bit = np.uint64(1) << np.uint64(idx & 63)
        for s_i in range(two_t):
            val = int(synd[s_i])
            base = s_i * m
            for b in range(m):
                if (val >> b) & 1:
                    init[base + b, w] |= bit
        for s in range(t):
            lval = int(loc_seed[idx][s])
            mval = int(mag_seed[idx][s])
            lbase = (two_t + s) * m
            mbase = (two_t + t + s) * m
            for b in range(m):
                if (lval >> b) & 1:
                    init[lbase + b, w] |= bit
                if (mval >> b) & 1:
                    init[mbase + b, w] |= bit

    end = g12.simulate_circuit_bitsliced(compiled.circuit, init)

    rem = n_cases & 63
    if rem:
        valid_mask = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)
        end[:, -1] &= valid_mask

    synd_q = two_t * m
    io_q = compiled.stats.io_qubits
    synd_ok = bool(np.array_equal(end[:synd_q], init[:synd_q]))
    anc_ok = bool(np.all(end[io_q:] == 0))

    got_loc: list[list[int]] = []
    got_mag: list[list[int]] = []
    for idx in range(n_cases):
        w = idx >> 6
        sh = np.uint64(idx & 63)
        lrow: list[int] = []
        mrow: list[int] = []
        for s in range(t):
            lval = 0
            mval = 0
            lbase = (two_t + s) * m
            mbase = (two_t + t + s) * m
            for b in range(m):
                if (end[lbase + b, w] >> sh) & np.uint64(1):
                    lval |= 1 << b
                if (end[mbase + b, w] >> sh) & np.uint64(1):
                    mval |= 1 << b
            lrow.append(lval)
            mrow.append(mval)
        got_loc.append(lrow)
        got_mag.append(mrow)
    return got_loc, got_mag, synd_ok and anc_ok
