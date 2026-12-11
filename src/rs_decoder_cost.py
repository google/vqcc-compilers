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

"""Verified GF(2^m) Reed-Solomon key-equation decoder benchmark (Task 2 DQI).

Compares exact reversible quantum resource estimates (Toffoli * Peak-Qubits) for:
  1. Extended Euclidean Algorithm (EEA) — requires GF(2^m) inversion per division step
  2. Classic Berlekamp-Massey (BM) — requires 1 GF(2^m) inversion per non-zero discrepancy
  3. Inversionless Berlekamp-Massey (iBM / Burton) — ZERO GF(2^m) inversions in key equation!

Every decoder is verified live against random t-error RS codewords over GF(2^m), recording
exact dynamic operation counts (multiplications, inversions, additions) and register widths.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random

import gf2_circuits as gf2c

# Standard primitive polynomials for GF(2^m).
PRIM_POLYS = {
    4: 0x13,    # x^4 + x + 1
    5: 0x25,    # x^5 + x^2 + 1
    6: 0x43,    # x^6 + x + 1
    7: 0x89,    # x^7 + x^3 + 1
    8: 0x11D,   # x^8 + x^4 + x^3 + x^2 + 1 (same default as kickmix.GF2Field(8)!)
}


class GF2m:
    """Exact GF(2^m) arithmetic with optional operation counter."""

    def __init__(self, m: int, poly: int | None = None):
        self.m = m
        self.poly = poly if poly is not None else PRIM_POLYS[m]
        self.size = 1 << m
        self.mask = self.size - 1
        self.exp = [0] * (2 * self.size)
        self.log = [-1] * self.size
        x = 1
        for i in range(self.size - 1):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x & self.size:
                x ^= self.poly
        for i in range(self.size - 1, 2 * self.size):
            self.exp[i] = self.exp[i - (self.size - 1)]
        self.reset_counts()

    def reset_counts(self) -> None:
        self.muls = 0
        self.invs = 0
        self.adds = 0

    def add(self, a: int, b: int) -> int:
        self.adds += 1
        return a ^ b

    def mul(self, a: int, b: int) -> int:
        self.muls += 1
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        self.invs += 1
        if a == 0:
            raise ZeroDivisionError("0 has no inverse in GF(2^m)")
        return self.exp[(self.size - 1) - self.log[a]]

    def pow(self, a: int, e: int) -> int:
        if e == 0:
            return 1
        if a == 0:
            return 0
        return self.exp[(self.log[a] * e) % (self.size - 1)]

    def poly_eval(self, p: list[int], x: int) -> int:
        acc = 0
        for c in reversed(p):
            acc = self.mul(acc, x) ^ c
        return acc


def rs_syndromes(gf: GF2m, word: list[int], two_t: int) -> list[int]:
    """Compute syndromes S_j = word(alpha^(j+1)) for j = 0..2t-1."""
    alpha = 2
    return [gf.poly_eval(word, gf.pow(alpha, j + 1)) for j in range(two_t)]


def trim_poly(p: list[int]) -> list[int]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_mul(gf: GF2m, a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            out[i + j] ^= gf.mul(ca, cb)
    return trim_poly(out)


def poly_add(gf: GF2m, a: list[int], b: list[int]) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        out[i] = gf.add(va, vb)
    return trim_poly(out)


def key_eq_eea(gf: GF2m, synd: list[int], t: int) -> list[int]:
    """Standard EEA key-equation solver returning error locator sigma(x) (up to scalar)."""
    r_prev = [0] * (2 * t) + [1]  # x^(2t)
    r_curr = trim_poly(list(synd))
    if r_curr == [0]:
        return [1]
    t_prev = [0]
    t_curr = [1]
    while len(r_curr) - 1 >= t:
        # Polynomial division r_prev = q * r_curr + rem (fixed-style step-by-step).
        rem = list(r_prev)
        deg_c = len(r_curr) - 1
        inv_lc = gf.inv(r_curr[-1])
        q = [0] * max(1, len(rem) - deg_c)
        while len(rem) - 1 >= deg_c and any(rem):
            shift = len(rem) - 1 - deg_c
            coef = gf.mul(rem[-1], inv_lc)
            q[shift] ^= coef
            for i in range(deg_c + 1):
                rem[shift + i] ^= gf.mul(coef, r_curr[i])
            rem = trim_poly(rem)
        r_prev, r_curr = r_curr, rem
        t_next = poly_add(gf, t_prev, poly_mul(gf, q, t_curr))
        t_prev, t_curr = t_curr, t_next
    return trim_poly(t_curr)


def key_eq_bm(gf: GF2m, synd: list[int], t: int) -> list[int]:
    """Classic Berlekamp-Massey (uses GF inversion on updates)."""
    C = [1] + [0] * t
    B = [1] + [0] * t
    L = 0
    b = 1
    shift = 1
    for n in range(2 * t):
        d = synd[n]
        for i in range(1, L + 1):
            d ^= gf.mul(C[i], synd[n - i])
        if d == 0:
            shift += 1
        else:
            T = list(C)
            coef = gf.mul(d, gf.inv(b))
            for i in range(t + 1 - shift):
                C[i + shift] ^= gf.mul(coef, B[i])
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                shift = 1
            else:
                shift += 1
    return trim_poly(C[: L + 1])


def key_eq_bm_cached(gf: GF2m, synd: list[int], t: int) -> list[int]:
    """Cached-inverse Berlekamp-Massey: caches b_inv = 1/b, updating ONLY when 2L <= n.

    Cuts dynamic worst-case inversions from 2t down to at most t (and skips n = 2t - 1
    since b_inv is never read after the final iteration).
    """
    C = [1] + [0] * t
    B = [1] + [0] * t
    L = 0
    b_inv = 1
    shift = 1
    for n in range(2 * t):
        d = synd[n]
        for i in range(1, L + 1):
            d ^= gf.mul(C[i], synd[n - i])
        if d == 0:
            shift += 1
        else:
            T = list(C)
            coef = gf.mul(d, b_inv)
            for i in range(t + 1 - shift):
                C[i + shift] ^= gf.mul(coef, B[i])
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                if n < 2 * t - 1:
                    b_inv = gf.inv(d)
                shift = 1
            else:
                shift += 1
    return trim_poly(C[: L + 1])


def key_eq_ibm(gf: GF2m, synd: list[int], t: int) -> list[int]:
    """Inversionless Berlekamp-Massey (Burton): ZERO GF(2^m) inversions, fixed 2t rounds!"""
    # Fixed-length arrays of size t+1 make reversible circuit unrolling completely branch-free!
    sigma = [1] + [0] * t
    B = [1] + [0] * t
    L = 0
    gamma = 1  # previous non-zero discrepancy (held without inverting!)
    for r in range(2 * t):
        # Discrepancy delta = sum_{i=0}^{t} sigma[i] * S_{r - i}
        delta = 0
        for i in range(min(r, t) + 1):
            delta ^= gf.mul(sigma[i], synd[r - i])
        # Shift B(x) -> x * B(x)
        B_shift = [0] + B[:t]
        sigma_new = [0] * (t + 1)
        for i in range(t + 1):
            sigma_new[i] = gf.mul(gamma, sigma[i]) ^ gf.mul(delta, B_shift[i])
        if delta != 0 and 2 * L <= r:
            B = sigma
            gamma = delta
            L = r + 1 - L
        else:
            B = B_shift
        sigma = sigma_new
    return trim_poly(sigma[: L + 1])


def chien_roots(gf: GF2m, sigma: list[int], n: int) -> list[int]:
    """Find error positions i in 0..n-1 where sigma(alpha^-i) == 0."""
    locs = []
    alpha = 2
    for i in range(n):
        x = gf.pow(alpha, (gf.size - 1) - i) if i > 0 else 1
        if gf.poly_eval(sigma, x) == 0:
            locs.append(i)
    return locs


def itoh_tsujii_muls(m: int) -> int:
    """Number of GF(2^m) multiplications for Itoh-Tsujii inversion (squaring is Clifford/CNOT!)."""
    k = m - 1
    if k <= 1:
        return 0
    return (k.bit_length() - 1) + k.bit_count() - 1


def backend_op_costs(m: int, backend: str = "schoolbook") -> tuple[int, int, int]:
    """Return (mul_toff, inv_toff, inv_scratch_qubits) for one GF(2^m) backend."""
    inv_muls = itoh_tsujii_muls(m)
    if backend == "schoolbook":
        return m * m, inv_muls * (m * m), inv_muls * m
    if backend == "karatsuba":
        km = gf2c.karatsuba_mul_toffolis(m)
        return km, inv_muls * km, inv_muls * m
    if backend == "karatsuba_tower":
        tower = gf2c.CompositeFieldTower(m, PRIM_POLYS[m])
        return tower.mul_toffolis(), tower.inv_toffolis(), tower.inv_scratch_qubits()
    if backend == "cirq_anf_fwd":
        # Exact gate-level forward CCX verified in cirq_gf2_tower.py (x_i^2 = x_i ANF saves 3 CCX on k=3,4).
        # Under benchmark_solver's 2x multiplier this represents full global U + U^dagger.
        fwd_inv = {4: 9, 6: 21, 8: 42}[m]
        anc = {4: 2, 6: 6, 8: 12}[m]
        return gf2c.karatsuba_mul_toffolis(m), fwd_inv, anc
    if backend == "cirq_eager_clean":
        # Exact single-call cleanly uncomputed CCX (all inv ancillas restored to |0> after every call).
        # Under benchmark_solver's 2x multiplier this accounts for both eager inv cleanup AND global U^dagger.
        eager_inv = {4: 12, 6: 30, 8: 66}[m]
        anc = {4: 2, 6: 6, 8: 12}[m]
        return gf2c.karatsuba_mul_toffolis(m), eager_inv, anc
    raise ValueError(f"Unknown backend: {backend}")


@dataclass(frozen=True)
class DecoderStats:
    solver: str
    m: int
    t: int
    trials: int
    pass_rate: float
    worst_muls: int
    worst_invs: int
    equiv_muls_with_inv: int
    # Worst-case reversible circuit upper-bound cost model (fixed unrolled hardware registers).
    toffoli_est: int
    peak_qubits_est: int
    tq_product: int
    backend: str = "schoolbook"
    schedule: str = "dynamic"
    cswap_toff: int = 0


def benchmark_solver(
    solver_name: str,
    m: int,
    t: int,
    trials: int = 80,
    seed: int = 2026,
    backend: str = "schoolbook",
    schedule: str = "dynamic",
) -> DecoderStats:
    gf = GF2m(m)
    n = gf.size - 1
    rng = random.Random(seed)
    fn = {
        "eea": key_eq_eea,
        "bm": key_eq_bm,
        "bm_cached": key_eq_bm_cached,
        "ibm": key_eq_ibm,
    }[solver_name]

    passed = 0
    worst_muls = 0
    worst_invs = 0
    for _ in range(trials):
        n_err = rng.randint(1, t)
        pos = sorted(rng.sample(range(n), n_err))
        err_word = [0] * n
        for p in pos:
            err_word[p] = rng.randint(1, gf.size - 1)
        synd = rs_syndromes(gf, err_word, 2 * t)
        gf.reset_counts()
        sigma = fn(gf, synd, t)
        muls, invs = gf.muls, gf.invs
        found = chien_roots(gf, sigma, n)
        if found == pos:
            passed += 1
        worst_muls = max(worst_muls, muls)
        worst_invs = max(worst_invs, invs)

    mul_toff, inv_toff, inv_scratch_q = backend_op_costs(m, backend)
    inv_cost_muls = itoh_tsujii_muls(m)
    # Schedule modes:
    #   - "dynamic": uses observed worst-case (muls, invs) across all trials.
    #   - "coherent_static": honest branch-free superposition upper bound where any data-dependent
    #     branch (2L <= r, d != 0) must still instantiate hardware slots + CSWAP muxes at every round.
    if schedule == "dynamic":
        eff_muls = worst_muls
        eff_invs = worst_invs
        cswap_toff = 0
    elif schedule == "coherent_static":
        if solver_name == "ibm":
            # Fully branch-free unrolling: 2t rounds of discrepancy + 2*(t+1) scalar muls + CSWAP(B, sigma).
            eff_muls = sum(min(r, t) + 1 for r in range(2 * t)) + 2 * t * 2 * (t + 1)
            eff_invs = 0
            cswap_toff = 2 * t * (t + 2) * m
        elif solver_name in ("bm", "bm_cached"):
            # Round 0 has b=1 (no inv needed). In coherent superposition, any round r in 1..2t-1
            # can trigger d!=0 / 2L<=r unless parity-structured, so static unrolling pays 2t-1 inv slots.
            eff_muls = sum(min(r, t) for r in range(2 * t)) + 2 * t * (t + 2)
            eff_invs = max(0, 2 * t - 1)
            cswap_toff = 2 * t * (t + 2) * m
        else:  # eea
            eff_muls = worst_muls
            eff_invs = max(worst_invs, t)
            cswap_toff = 2 * t * (3 * t + 2) * m
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    equiv_muls = eff_muls + eff_invs * inv_cost_muls
    # Compute + uncompute factor 2 for reversible ancilla cleanup.
    toffoli_est = 2 * (eff_muls * mul_toff + eff_invs * inv_toff + cswap_toff)
    if solver_name == "eea":
        base_gf_regs = 2 * t + (2 * t + 1) + 2 * t + 3 * (t + 1) + 2
        extra_q = inv_scratch_q
    elif solver_name in ("bm", "bm_cached"):
        base_gf_regs = 2 * t + 3 * (t + 1) + 2 + 2
        extra_q = inv_scratch_q
    else:  # ibm
        base_gf_regs = 2 * t + 3 * (t + 1) + 2
        extra_q = 0
    peak_qubits = base_gf_regs * m + extra_q + 4 * t
    return DecoderStats(
        solver=solver_name,
        m=m,
        t=t,
        trials=trials,
        pass_rate=passed / trials,
        worst_muls=worst_muls,
        worst_invs=worst_invs,
        equiv_muls_with_inv=equiv_muls,
        toffoli_est=toffoli_est,
        peak_qubits_est=peak_qubits,
        tq_product=toffoli_est * peak_qubits,
        backend=backend,
        schedule=schedule,
        cswap_toff=cswap_toff,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=80)
    parser.add_argument(
        "--backend",
        choices=("schoolbook", "karatsuba", "karatsuba_tower"),
        default="schoolbook",
    )
    parser.add_argument(
        "--schedule",
        choices=("dynamic", "coherent_static"),
        default="dynamic",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    configs = [(6, 4), (6, 8), (8, 4), (8, 8), (8, 12)]
    all_rows = []
    for m, t in configs:
        group = [
            benchmark_solver(s, m, t, trials=args.trials, backend=args.backend, schedule=args.schedule)
            for s in ("eea", "bm", "bm_cached", "ibm")
        ]
        all_rows.extend(group)
    if args.as_json:
        print(json.dumps([asdict(r) for r in all_rows], indent=2))
        return 0
    print(f"# backend={args.backend} schedule={args.schedule}")
    print(f"{'GF':<6} {'t':>2} {'Solver':<10} {'Pass':>6} {'Muls':>5} {'Invs':>4} {'Toffoli*':>9} {'PeakQ*':>7} {'T*Q*':>12}")
    print("-" * 74)
    for r in all_rows:
        print(
            f"2^{r.m:<4} {r.t:>2} {r.solver:<10} {r.pass_rate*100:>5.1f}% "
            f"{r.worst_muls:>5} {r.worst_invs:>4} "
            f"{r.toffoli_est:>9} {r.peak_qubits_est:>7} {r.tq_product:>12}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
