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

"""Exact bit-level GF(2^m) Karatsuba multiplication & composite-field tower inversion.

Counts every nonlinear GF(2) AND gate (Toffoli in reversible compute; XOR / fixed-matrix
basis maps / polynomial modular reduction / squaring are pure CNOT/Clifford = 0 Toffolis).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AndCounter:
    ands: int = 0

    def reset(self) -> None:
        self.ands = 0

    def bit_and(self, x: int, y: int) -> int:
        self.ands += 1
        return (x & 1) & (y & 1)


def _poly_mul_karatsuba_bits(a: int, b: int, width: int, ctr: AndCounter) -> int:
    """Multiply two GF(2)[x] polynomials of degree < width with exact AND count."""
    if width == 1:
        return ctr.bit_and(a, b)
    if width == 2:
        a0, a1 = a & 1, (a >> 1) & 1
        b0, b1 = b & 1, (b >> 1) & 1
        p0 = ctr.bit_and(a0, b0)
        p1 = ctr.bit_and(a1, b1)
        p01 = ctr.bit_and(a0 ^ a1, b0 ^ b1)
        return p0 | ((p01 ^ p0 ^ p1) << 1) | (p1 << 2)
    if width == 3:
        a0, a1, a2 = a & 1, (a >> 1) & 1, (a >> 2) & 1
        b0, b1, b2 = b & 1, (b >> 1) & 1, (b >> 2) & 1
        p0 = ctr.bit_and(a0, b0)
        p1 = ctr.bit_and(a1, b1)
        p2 = ctr.bit_and(a2, b2)
        p01 = ctr.bit_and(a0 ^ a1, b0 ^ b1)
        p02 = ctr.bit_and(a0 ^ a2, b0 ^ b2)
        p12 = ctr.bit_and(a1 ^ a2, b1 ^ b2)
        c0 = p0
        c1 = p01 ^ p0 ^ p1
        c2 = p02 ^ p0 ^ p2 ^ p1
        c3 = p12 ^ p1 ^ p2
        c4 = p2
        return c0 | (c1 << 1) | (c2 << 2) | (c3 << 3) | (c4 << 4)

    lo_w = width // 2
    hi_w = width - lo_w
    mask_lo = (1 << lo_w) - 1
    a_lo, a_hi = a & mask_lo, a >> lo_w
    b_lo, b_hi = b & mask_lo, b >> lo_w
    z0 = _poly_mul_karatsuba_bits(a_lo, b_lo, lo_w, ctr)
    z2 = _poly_mul_karatsuba_bits(a_hi, b_hi, hi_w, ctr)
    z1 = _poly_mul_karatsuba_bits(a_lo ^ a_hi, b_lo ^ b_hi, max(lo_w, hi_w), ctr)
    mid = z1 ^ z0 ^ z2
    return z0 ^ (mid << lo_w) ^ (z2 << (2 * lo_w))


def _poly_mod(prod: int, poly: int, m: int) -> int:
    """Linear reduction mod poly (CNOT-only in hardware, 0 Toffolis)."""
    for bit in range(2 * m - 2, m - 1, -1):
        if (prod >> bit) & 1:
            prod ^= poly << (bit - m)
    return prod


def gf_mul_karatsuba(a: int, b: int, m: int, poly: int, ctr: AndCounter | None = None) -> int:
    """Exact GF(2^m) multiplication using recursive Karatsuba (returns product)."""
    c = ctr if ctr is not None else AndCounter()
    prod = _poly_mul_karatsuba_bits(a, b, m, c)
    return _poly_mod(prod, poly, m)


def karatsuba_mul_toffolis(m: int) -> int:
    """Exact AND-gate (Toffoli) count for one m-bit GF(2^m) Karatsuba multiply."""
    ctr = AndCounter()
    _poly_mul_karatsuba_bits(0, 0, m, ctr)
    return ctr.ands


def _gf_square_linear(a: int, m: int, poly: int) -> int:
    """Squaring in GF(2^m): purely linear over GF(2) (0 Toffolis)."""
    spread = 0
    for i in range(m):
        if (a >> i) & 1:
            spread |= 1 << (2 * i)
    return _poly_mod(spread, poly, m)


def _invert_gf2_matrix(cols: list[int], m: int) -> list[int]:
    """Invert an m x m binary matrix represented by column bitmasks."""
    # Convert to rows [left | identity] for Gauss-Jordan over GF(2).
    rows = []
    for r in range(m):
        val = 0
        for c in range(m):
            if (cols[c] >> r) & 1:
                val |= 1 << c
        rows.append((val, 1 << r))

    for col in range(m):
        piv = None
        for r in range(col, m):
            if (rows[r][0] >> col) & 1:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular GF(2) basis matrix")
        rows[col], rows[piv] = rows[piv], rows[col]
        p_l, p_r = rows[col]
        for r in range(m):
            if r != col and ((rows[r][0] >> col) & 1):
                rows[r] = (rows[r][0] ^ p_l, rows[r][1] ^ p_r)

    inv_cols = [0] * m
    for r in range(m):
        for c in range(m):
            if (rows[r][1] >> c) & 1:
                inv_cols[c] |= 1 << r
    return inv_cols


def _apply_gf2_matrix(cols: list[int], x: int, m: int) -> int:
    """Linear map over GF(2) (pure CNOTs, 0 Toffolis)."""
    out = 0
    for i in range(m):
        if (x >> i) & 1:
            out ^= cols[i]
    return out


SUBFIELD_POLYS = {
    2: 0x7,   # x^2 + x + 1
    3: 0xB,   # x^3 + x + 1
    4: 0x13,  # x^4 + x + 1
}


class CompositeFieldTower:
    """Quadratic tower GF((2^k)^2) = GF(2^k)[y] / (y^2 + y + nu) isomorphic to GF(2^(2k)).

    Basis transformations to/from the canonical polynomial basis are pure CNOT layers
    (0 Toffolis). Inversion reduces to 1 norm mul + 1 subfield inv + 2 scale muls.
    """

    def __init__(self, m: int, poly: int):
        if m % 2 != 0 or (m // 2) not in SUBFIELD_POLYS:
            raise ValueError(f"Unsupported even degree m={m}; supported: 4, 6, 8")
        self.m = m
        self.poly = poly
        self.k = m // 2
        self.sub_poly = SUBFIELD_POLYS[self.k]
        self.sub_size = 1 << self.k
        self.sub_mask = self.sub_size - 1

        self.nu = self._find_irreducible_nu()
        self.fwd_cols, self.inv_cols = self._build_isomorphism()

    def _sub_mul_raw(self, a: int, b: int, ctr: AndCounter | None = None) -> int:
        return gf_mul_karatsuba(a, b, self.k, self.sub_poly, ctr)

    def _sub_sq(self, a: int) -> int:
        return _gf_square_linear(a, self.k, self.sub_poly)

    def _sub_inv(self, a: int, ctr: AndCounter | None = None) -> int:
        """Itoh-Tsujii inversion in GF(2^k) using minimal subfield Karatsuba muls."""
        if a == 0:
            raise ZeroDivisionError("0 has no inverse in subfield")
        if self.k == 2:
            # a^(2^2 - 2) = a^2 (pure Clifford, 0 Toffolis!)
            return self._sub_sq(a)
        if self.k == 3:
            # a^6 = a^2 * a^4 (1 mul)
            a2 = self._sub_sq(a)
            a4 = self._sub_sq(a2)
            return self._sub_mul_raw(a2, a4, ctr)
        if self.k == 4:
            # a^14 = (a * a^2)^4 * a^2 (2 muls)
            a2 = self._sub_sq(a)
            a3 = self._sub_mul_raw(a, a2, ctr)
            a12 = self._sub_sq(self._sub_sq(a3))
            return self._sub_mul_raw(a12, a2, ctr)
        raise AssertionError("unreachable")

    def _sub_trace(self, x: int) -> int:
        acc = x
        cur = x
        for _ in range(self.k - 1):
            cur = self._sub_sq(cur)
            acc ^= cur
        return acc

    def _find_irreducible_nu(self) -> int:
        """Pick smallest nu in GF(2^k) with Tr(nu) == 1 so y^2 + y + nu is irreducible."""
        for nu in range(1, self.sub_size):
            if self._sub_trace(nu) == 1:
                return nu
        raise RuntimeError("No irreducible quadratic found")

    def _tower_mul_pair(
        self, a0: int, a1: int, b0: int, b1: int, ctr: AndCounter | None = None
    ) -> tuple[int, int]:
        """Multiply (a0 + a1*y) * (b0 + b1*y) mod (y^2 + y + nu) in 3 subfield muls."""
        p0 = self._sub_mul_raw(a0, b0, ctr)
        p1 = self._sub_mul_raw(a1, b1, ctr)
        p_sum = self._sub_mul_raw(a0 ^ a1, b0 ^ b1, ctr)
        # Multiplication by constant nu is purely linear over GF(2) (0 Toffolis!).
        nu_p1 = self._sub_mul_raw(self.nu, p1, None)
        return p0 ^ nu_p1, p_sum ^ p0

    def _pack(self, c0: int, c1: int) -> int:
        return (c0 & self.sub_mask) | ((c1 & self.sub_mask) << self.k)

    def _unpack(self, z: int) -> tuple[int, int]:
        return z & self.sub_mask, (z >> self.k) & self.sub_mask

    def _eval_poly_in_tower(self, z0: int, z1: int) -> tuple[int, int]:
        acc0, acc1 = 0, 0
        for deg in range(self.m, -1, -1):
            acc0, acc1 = self._tower_mul_pair(acc0, acc1, z0, z1)
            if (self.poly >> deg) & 1:
                acc0 ^= 1
        return acc0, acc1

    def _build_isomorphism(self) -> tuple[list[int], list[int]]:
        """Find tower root of self.poly and build forward/inverse GF(2) basis matrices."""
        for cand in range(2, 1 << self.m):
            r0, r1 = self._unpack(cand)
            if self._eval_poly_in_tower(r0, r1) == (0, 0):
                cols = []
                p0, p1 = 1, 0
                for _ in range(self.m):
                    cols.append(self._pack(p0, p1))
                    p0, p1 = self._tower_mul_pair(p0, p1, r0, r1)
                return cols, _invert_gf2_matrix(cols, self.m)
        raise RuntimeError(f"Failed to embed poly={hex(self.poly)} into GF((2^{self.k})^2)")

    def to_tower(self, a: int) -> int:
        return _apply_gf2_matrix(self.fwd_cols, a, self.m)

    def from_tower(self, z: int) -> int:
        return _apply_gf2_matrix(self.inv_cols, z, self.m)

    def mul(self, a: int, b: int, ctr: AndCounter | None = None) -> int:
        a0, a1 = self._unpack(self.to_tower(a))
        b0, b1 = self._unpack(self.to_tower(b))
        c0, c1 = self._tower_mul_pair(a0, a1, b0, b1, ctr)
        return self.from_tower(self._pack(c0, c1))

    def inv(self, a: int, ctr: AndCounter | None = None) -> int:
        """Exact GF(2^(2k)) inversion via quadratic norm reduction + subfield Itoh-Tsujii."""
        if a == 0:
            raise ZeroDivisionError("0 has no inverse in GF(2^m)")
        a0, a1 = self._unpack(self.to_tower(a))
        # Norm N = nu * a1^2 + a0^2 + a0*a1; nu * a1^2 and a0^2 are pure CNOT (0 Toffolis!).
        a0_sq = self._sub_sq(a0)
        a1_sq = self._sub_sq(a1)
        nu_a1_sq = self._sub_mul_raw(self.nu, a1_sq, None)
        norm = nu_a1_sq ^ a0_sq ^ self._sub_mul_raw(a0, a1, ctr)
        norm_inv = self._sub_inv(norm, ctr)
        out0 = self._sub_mul_raw(norm_inv, a0 ^ a1, ctr)
        out1 = self._sub_mul_raw(norm_inv, a1, ctr)
        return self.from_tower(self._pack(out0, out1))

    def mul_toffolis(self) -> int:
        ctr = AndCounter()
        self.mul(1, 1, ctr)
        return ctr.ands

    def inv_toffolis(self) -> int:
        ctr = AndCounter()
        self.inv(1, ctr)
        return ctr.ands

    def inv_scratch_qubits(self) -> int:
        """Subfield scratch registers (norm, a0*a1, subfield Itoh-Tsujii temps)."""
        sub_inv_temps = {2: 0, 3: 1, 4: 2}[self.k]
        return (2 + sub_inv_temps) * self.k
