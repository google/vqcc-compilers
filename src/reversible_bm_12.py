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

"""Clean-room in-place delta-log reversible Berlekamp-Massey over GF(2^m).

Replaces full polynomial history snapshots (`~2(t+1)*m = 864` qubits/step for
RS(4095, 4025, t=35)) and Bennett pebbling recomputation with a minimal
`m + 1 = 13` bits/step history log (`2t * (m + 1) = 910` history qubits total!).

Bijectivity (holds for ALL syndromes including uncorrectable random vectors):
  Keep `sigma` and `B` of length `2t + 1` (since `deg(B) <= r <= 2t` at step `r`,
  no nonzero coefficient ever shifts off the end).
  At step `r in 0..2t-1`:
    - Compute discrepancy `delta = S[r] ^ sum_{j=1..L} sigma[j] * S[r-j]`.
    - Case `flag = 0` (`delta == 0` or `2*L > r`):
        Log `(delta, 0)`. If `delta != 0`, `sigma[j] ^= (delta / b) * B[j-1]`.
        Shift `B <- x * B`.
        Exact inverse: unshift `B <- B / x`; if `delta != 0`, XOR same update.
    - Case `flag = 1` (`delta != 0` and `2*L <= r`):
        Log `(b_old, 1)`. Set `T = sigma`, `sigma[j] ^= (delta / b_old) * B[j-1]`,
        `B <- T`, `b <- delta`, `L <- r + 1 - L`.
        Exact inverse: `b_old = rec_val`, `delta = b`, `L <- r + 1 - L`,
        `sigma_old = B`, `B_old[j-1] = (b_old / delta) * (sigma_new[j] ^ sigma_old[j])`.
"""

from __future__ import annotations

from dataclasses import dataclass

import gf2_tower12 as g12
import register_allocator as ra


class FastGF2m:
    """Fast log/exp lookup GF(2^m) supporting m=12 (default poly 0x1053)."""

    def __init__(self, m: int = 12, poly: int = g12.DEFAULT_GF4096_POLY) -> None:
        self.m = m
        self.poly = poly
        self.size = 1 << m
        self.order = self.size - 1
        self.exp = [0] * (2 * self.order + 2)
        self.log = [-1] * self.size
        x = 1
        for i in range(self.order):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x & self.size:
                x ^= poly
        if x != 1:
            raise ValueError(f"Polynomial {hex(poly)} is not primitive for GF(2^{m})")
        for i in range(self.order, len(self.exp)):
            self.exp[i] = self.exp[i - self.order]

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("0 has no inverse")
        return self.exp[self.order - self.log[a]]

    def div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("division by 0")
        if a == 0:
            return 0
        return self.exp[self.log[a] + self.order - self.log[b]]

    def pow_alpha(self, e: int) -> int:
        return self.exp[e % self.order]


@dataclass
class RevBMState:
    """Mutable register state of in-place reversible Berlekamp-Massey."""

    sigma: list[int]
    b_poly: list[int]
    b_scalar: int
    length: int
    log: list[tuple[int, int]]  # (rec_val: m bits, rec_flag: 1 bit) per step


def init_rev_bm(two_t: int) -> RevBMState:
    w = two_t + 1
    sigma = [0] * w
    b_poly = [0] * w
    sigma[0] = 1
    b_poly[0] = 1
    return RevBMState(sigma=sigma, b_poly=b_poly, b_scalar=1, length=0, log=[])


def rev_bm_step_forward(gf: FastGF2m, synd: list[int], r: int, st: RevBMState) -> None:
    """Apply step `r` in-place, appending exactly one `(m-bit val, 1-bit flag)` record."""
    w = len(st.sigma)
    delta = synd[r]
    for j in range(1, st.length + 1):
        sj = st.sigma[j]
        if sj:
            delta ^= gf.mul(sj, synd[r - j])

    if delta != 0 and 2 * st.length <= r:
        b_old = st.b_scalar
        st.log.append((b_old, 1))
        scale = gf.div(delta, b_old)
        old_sigma = st.sigma[:]
        for j in range(1, w):
            bj = st.b_poly[j - 1]
            if bj:
                st.sigma[j] ^= gf.mul(scale, bj)
        st.b_poly = old_sigma
        st.b_scalar = delta
        st.length = r + 1 - st.length
    else:
        st.log.append((delta, 0))
        if delta != 0:
            scale = gf.div(delta, st.b_scalar)
            for j in range(1, w):
                bj = st.b_poly[j - 1]
                if bj:
                    st.sigma[j] ^= gf.mul(scale, bj)
        # Shift B <- x * B (safe: deg(B) <= r < 2t so b_poly[w-1] == 0 before shift).
        if st.b_poly[w - 1] != 0:
            raise AssertionError(f"Overflow shifting B at step r={r}")
        st.b_poly = [0] + st.b_poly[:-1]


def rev_bm_step_inverse(gf: FastGF2m, synd: list[int], r: int, st: RevBMState) -> None:
    """Exact inverse of step `r`, restoring `(sigma, b_poly, b_scalar, length)` and clearing log."""
    w = len(st.sigma)
    rec_val, rec_flag = st.log.pop()
    if rec_flag == 1:
        b_old = rec_val
        delta = st.b_scalar
        scale_inv = gf.div(b_old, delta)
        old_sigma = st.b_poly[:]
        old_b = [0] * w
        for j in range(1, w):
            diff = st.sigma[j] ^ old_sigma[j]
            if diff:
                old_b[j - 1] = gf.mul(scale_inv, diff)
        st.sigma = old_sigma
        st.b_poly = old_b
        st.b_scalar = b_old
        st.length = r + 1 - st.length
    else:
        delta = rec_val
        if st.b_poly[0] != 0:
            raise AssertionError(f"Expected b_poly[0]==0 on unshift at step r={r}")
        st.b_poly = st.b_poly[1:] + [0]
        if delta != 0:
            scale = gf.div(delta, st.b_scalar)
            for j in range(1, w):
                bj = st.b_poly[j - 1]
                if bj:
                    st.sigma[j] ^= gf.mul(scale, bj)

    # Verify the popped record matches re-computed discrepancy (clean uncompute check).
    chk_delta = synd[r]
    for j in range(1, st.length + 1):
        sj = st.sigma[j]
        if sj:
            chk_delta ^= gf.mul(sj, synd[r - j])
    if rec_flag == 1:
        assert chk_delta != 0 and 2 * st.length <= r
    else:
        assert chk_delta == rec_val and not (chk_delta != 0 and 2 * st.length <= r)


def rev_bm_solve_and_uncompute(
    gf: FastGF2m, synd: list[int], t: int
) -> tuple[list[int], bool]:
    """Run forward reversible BM, copy `sigma[0..t]`, uncompute back to initial state."""
    two_t = 2 * t
    if len(synd) != two_t:
        raise ValueError(f"Expected {two_t} syndromes, got {len(synd)}")
    st = init_rev_bm(two_t)
    for r in range(two_t):
        rev_bm_step_forward(gf, synd, r, st)
    sigma_out = st.sigma[: t + 1]
    for r in range(two_t - 1, -1, -1):
        rev_bm_step_inverse(gf, synd, r, st)

    init = init_rev_bm(two_t)
    clean = (
        st.sigma == init.sigma
        and st.b_poly == init.b_poly
        and st.b_scalar == init.b_scalar
        and st.length == init.length
        and len(st.log) == 0
    )
    return sigma_out, clean


def estimate_delta_log_rs_decoder(
    n: int = 4095,
    t: int = 35,
    prim: ra.FieldPrimitiveCost = ra.GF4096_VERIFIED,
    full_poly_width: bool = True,
) -> ra.RSDecoderEstimate:
    """Resource estimate for in-place `(m+1)`-bit/step delta-log reversible BM + compact Forney.

    With `full_poly_width=True`, `sigma` and `B` have width `2t+1` (bijective on ALL
    syndromes including uncorrectable noise). With `full_poly_width=False`, width `t+1`
    (valid `<= t`-error codewords; still 0 pebbling recomputation).
    """
    m = prim.m
    two_t = 2 * t
    io_q = two_t * m + two_t * m  # 2t syndromes + t sparse (pos, val) pairs
    poly_w = (two_t + 1) if full_poly_width else (t + 1)
    len_bits = (two_t + 1).bit_length()
    sigma_out_q = (t + 1) * m

    history_q = two_t * (m + 1)  # 13 bits/step * 70 = 910 Q!
    key_work_q = (
        2 * poly_w * m   # in-place sigma + B
        + m              # b_scalar
        + len_bits       # L
        + history_q      # (rec_val, rec_flag) log
        + 2 * m          # delta + scale scratch
        + prim.inv_anc   # 18 clean anc for tower inv
    )
    # Forward step: discrepancy (t muls) + inv (1) + scale (1 mul) + poly update (poly_w-1 muls)
    # + conditional swap (poly_w * m CSWAPs) + L comparison/update (~2*len_bits).
    step_ccx = (
        (t + 1 + (poly_w - 1)) * prim.mul_ccx
        + prim.inv_ccx
        + poly_w * m
        + 2 * len_bits
    )
    # Compute + copy sigma_out (0 CCX) + exact inverse (2x, ZERO pebbling blowup!).
    key_eq_ccx = 2 * two_t * step_ccx

    # Streaming Chien + compacted t-slot Forney (identical to register_allocator.py).
    chien_ccx = 2 * n * (m - 1)
    omega_ccx = 2 * (t * (t + 1) // 2) * prim.mul_ccx
    cnt_bits = (t + 1).bit_length()
    pack_ccx = 2 * n * (t + m + cnt_bits)
    slot_ccx = 2 * t * ((t + t // 2 + 1) * prim.mul_ccx + prim.inv_ccx)
    forney_ccx = omega_ccx + pack_ccx + slot_ccx

    cf_work_q = (
        t * m          # omega(x)
        + t * m        # packed roots
        + (t + 1) * m  # stepping sigma copy
        + 2 * m + prim.inv_anc + cnt_bits + m
    )
    alloc = ra.allocate_registers(
        [
            ra.RegisterSpan("io", io_q, 0, 3, pinned=True),
            ra.RegisterSpan("sigma_out", sigma_out_q, 0, 3),
            ra.RegisterSpan("key_eq_work", key_work_q, 0, 1),
            ra.RegisterSpan("cf_work", cf_work_q, 1, 2),
            ra.RegisterSpan("key_eq_uncomp", key_work_q, 2, 3),
        ],
        strategy="best",
    )
    peak_q = alloc.peak_qubits
    total_ccx = key_eq_ccx + chien_ccx + forney_ccx
    label = "synd_bm_deltalog_full" if full_poly_width else "synd_bm_deltalog_t"
    return ra.RSDecoderEstimate(
        label=label,
        io_mode="syndrome_sparse",
        solver="bm_deltalog",
        forney_mode="streaming_compacted",
        pebbles_used=1,
        peak_qubits=peak_q,
        key_eq_ccx=key_eq_ccx,
        chien_ccx=chien_ccx,
        forney_ccx=forney_ccx,
        total_ccx=total_ccx,
        qt_cost=float(peak_q) * float(total_ccx),
        q2t_cost=float(peak_q) * float(peak_q) * float(total_ccx),
    )
