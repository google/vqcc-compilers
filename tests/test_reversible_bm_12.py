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

"""Exact tests for in-place 13-bit/step delta-log reversible BM over GF(2^12)."""

from __future__ import annotations

import random

import gf2_tower12 as g12
import register_allocator as ra
import reversible_bm_12 as rbm


def _sparse_syndromes(
    gf: rbm.FastGF2m, errors: list[tuple[int, int]], two_t: int
) -> list[int]:
    """Compute narrow-sense RS syndromes S_j = sum e_i * alpha^(pos_i * (j + 1))."""
    synd = [0] * two_t
    for pos, mag in errors:
        base = gf.pow_alpha(pos)
        cur = base
        for j in range(two_t):
            synd[j] ^= gf.mul(mag, cur)
            cur = gf.mul(cur, base)
    return synd


def _poly_eval(gf: rbm.FastGF2m, poly: list[int], x: int) -> int:
    acc = 0
    for c in reversed(poly):
        acc = gf.mul(acc, x) ^ c
    return acc


def test_fast_gf4096_matches_gf2_tower12() -> None:
    gf = rbm.FastGF2m(12, g12.DEFAULT_GF4096_POLY)
    rng = random.Random(123)
    for _ in range(256):
        a = rng.randrange(4096)
        b = rng.randrange(4096)
        assert gf.mul(a, b) == g12.gf4096_mul_scalar(a, b)
        if a:
            assert gf.inv(a) == g12.gf4096_inv_scalar(a)


def test_rev_bm_rs4095_t35_exact_recovery_and_clean_uncompute() -> None:
    """Verify exact locator recovery + strict state restoration on RS(4095, 4025, t=35)."""
    gf = rbm.FastGF2m(12, g12.DEFAULT_GF4096_POLY)
    rng = random.Random(2026)
    t = 35
    for n_err in (0, 1, 2, 10, 25, 34, 35, 35, 35):
        positions = sorted(rng.sample(range(4095), n_err))
        errors = [(p, rng.randrange(1, 4096)) for p in positions]
        synd = _sparse_syndromes(gf, errors, 2 * t)
        sigma, clean = rbm.rev_bm_solve_and_uncompute(gf, synd, t)
        assert clean, f"Failed clean uncompute for n_err={n_err}"
        assert sigma[0] == 1
        # Verify EVERY true error position is a root of sigma(alpha^-pos) == 0.
        for p in positions:
            x_inv = gf.pow_alpha(4095 - p) if p > 0 else 1
            assert _poly_eval(gf, sigma, x_inv) == 0
        # Verify exact degree == n_err (unique error locator for n_err <= t).
        deg = max(i for i, c in enumerate(sigma) if c != 0)
        assert deg == n_err


def test_rev_bm_unconditionally_bijective_on_uncorrectable_random_syndromes() -> None:
    """Must restore exact initial state even on arbitrary uncorrectable GF(2^12)^70 syndromes!"""
    gf = rbm.FastGF2m(12, g12.DEFAULT_GF4096_POLY)
    rng = random.Random(999)
    t = 35
    for _ in range(30):
        synd = [rng.randrange(4096) for _ in range(2 * t)]
        _, clean = rbm.rev_bm_solve_and_uncompute(gf, synd, t)
        assert clean


def test_delta_log_bm_crushes_bennett_pebbling_on_rs4095_q2t() -> None:
    peb_best = ra.compare_rs4095_q2t()[0]
    assert peb_best.label == "synd_bm_pebble_compact"
    dl_full = rbm.estimate_delta_log_rs_decoder(full_poly_width=True)
    dl_t = rbm.estimate_delta_log_rs_decoder(full_poly_width=False)
    assert dl_full.peak_qubits < peb_best.peak_qubits
    assert dl_full.total_ccx < peb_best.total_ccx
    # Strictly >10x better Q^2*T than even the optimal 8-pebble Bennett BM!
    assert peb_best.q2t_cost / dl_full.q2t_cost > 10.0
    assert dl_t.q2t_cost < dl_full.q2t_cost
