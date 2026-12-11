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

"""Clean-room gate-level reversible compiler for Benchmark I (invsqrt: 1/sqrt(x)).

Compiles fixed-point octave-binned piecewise-linear approximation of y = 1/sqrt(x)
on x in [1, 4) into pure reversible Clifford+CCX Cirq circuits and Kickmix (.kmx):

    |x> |out> |0...0>  -->  |x> |out XOR y_hat(x)> |0...0>

Key resource optimizations (parameter-agnostic, zero dirty-ancilla leakage):
  1. Hardware-free octave QROM binning on [1, 4):
       - [1, 2) gets 2^(a-1) bins of width 2^-(a-1) (2x finer where |f''| peaks).
       - [2, 4) gets 2^(a-1) bins of width 2^-(a-2).
       - Wired directly from input MSBs via two-branch Babbush unary iteration;
         only 1 CCX gates the single extra offset bit on [2, 4).
  2. Sign-free monotonic subtraction: since d/dx (1/sqrt(x)) < 0 on [1, 4),
     y = c0 - |c1| * u uses strictly unsigned c0 and |c1| (no sign bit).
  3. In-place two's-complement Cuccaro ripple subtraction with truncated partial
     products and shared clean-ancilla pool (QROM ancillas reused as carry chain).
  4. Compile-time bias-compensated integer c0 fitting: adds rounding half-ULP and
     centers partial-product truncation error in c0_int for 0 extra gates.
  5. Leaf-pair CX factoring inside unary iteration to cut CNOT count.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Sequence

import cirq
import numpy as np

import kickmix_bridge as kmx


@dataclass(frozen=True)
class InvSqrtConfig:
    """Bit-width and table parameters for fixed-point 1/sqrt(x) on [1, 4)."""

    in_frac_bits: int
    out_frac_bits: int
    addr_bits: int
    guard_bits: int = 2
    c1_frac_bits: int | None = None
    u_drop_bits: int = 0
    binning: str = "octave"  # "octave" (2^a bins) or "dyadic5" (11 * 2^(a-4) bins, -31.25% QROM)
    degree: int = 1          # 1 (piecewise linear) or 2 (piecewise quadratic Horner)
    c2_frac_bits: int | None = None
    u2_drop_bits: int | None = None
    compact_acc: bool = True  # Refit bins exceeding 2^wf - 1 down to 2^wf - 1 if err <= 2^-of

    def __post_init__(self) -> None:
        if self.in_frac_bits < 2:
            raise ValueError(f"in_frac_bits must be >= 2, got {self.in_frac_bits}")
        if self.out_frac_bits < 2:
            raise ValueError(f"out_frac_bits must be >= 2, got {self.out_frac_bits}")
        if self.binning not in ("octave", "dyadic5"):
            raise ValueError(f"binning must be 'octave' or 'dyadic5', got {self.binning!r}")
        if self.degree not in (1, 2):
            raise ValueError(f"degree must be 1 or 2, got {self.degree}")
        min_a = 4 if self.binning == "dyadic5" else 2
        if self.addr_bits < min_a or self.addr_bits > self.in_frac_bits + 1:
            raise ValueError(
                f"addr_bits for {self.binning!r} must be in [{min_a}, {self.in_frac_bits + 1}], got {self.addr_bits}"
            )
        if self.guard_bits < 0:
            raise ValueError(f"guard_bits must be >= 0, got {self.guard_bits}")
        if self.u_drop_bits < 0:
            raise ValueError(f"u_drop_bits must be >= 0, got {self.u_drop_bits}")
        if self.u2_drop_bits is not None and self.u2_drop_bits < 0:
            raise ValueError(f"u2_drop_bits must be >= 0, got {self.u2_drop_bits}")

    @property
    def in_bits(self) -> int:
        """Input width: 2 integer bits ([1, 4)) + in_frac_bits."""
        return self.in_frac_bits + 2

    @property
    def out_bits(self) -> int:
        """Output width: 1 integer bit ([0, 2)) + out_frac_bits."""
        return self.out_frac_bits + 1

    @property
    def work_frac_bits(self) -> int:
        return self.out_frac_bits + self.guard_bits

    @property
    def work_bits(self) -> int:
        """Accumulator width: 1 integer bit + work_frac_bits."""
        return self.work_frac_bits + 1

    @property
    def eff_c1_frac_bits(self) -> int:
        """Fractional bits for unsigned slope |c1| <= 0.5 on [1, 4)."""
        if self.c1_frac_bits is not None:
            return self.c1_frac_bits
        min_s = self.addr_bits - 2
        return max(4, self.work_frac_bits - min_s + 1)

    @property
    def c1_bits(self) -> int:
        """Width of unsigned |c1| < 0.5 on [1, 4): `eff_c1_frac_bits - 1` (dead MSB removed)."""
        return max(1, self.eff_c1_frac_bits - 1)

    @property
    def eff_c2_frac_bits(self) -> int:
        """Fractional bits for unsigned quadratic coefficient c2 <= 0.375 on [1, 4)."""
        if self.c2_frac_bits is not None:
            return self.c2_frac_bits
        min_s = self.addr_bits - 2
        return max(3, self.eff_c1_frac_bits - min_s)

    @property
    def c2_bits(self) -> int:
        """Width of unsigned c2 < 0.5 on [1, 4): `eff_c2_frac_bits - 1` (dead MSB removed)."""
        return max(1, self.eff_c2_frac_bits - 1)

    @property
    def eff_u2_drop_bits(self) -> int:
        """Offset LSBs dropped during stage-1 quadratic update `c1 -= c2 * u`."""
        return self.u_drop_bits if self.u2_drop_bits is None else self.u2_drop_bits

    @property
    def u_raw_bits(self) -> int:
        """Maximum offset width across regions (`f-a+2` for octave, `f-a+3` for dyadic5)."""
        extra = 3 if self.binning == "dyadic5" else 2
        return self.in_frac_bits - self.addr_bits + extra


@dataclass(frozen=True)
class OctaveTable:
    """Quantized unsigned integer (c0, |c1|, c2) tables for octave or dyadic5 binning."""

    config: InvSqrtConfig
    c0_lo: tuple[int, ...]  # [1, 2), length 2^(addr_bits - 1) for octave
    c1_lo: tuple[int, ...]
    c0_hi: tuple[int, ...]  # [2, 4), length 2^(addr_bits - 1) for octave
    c1_hi: tuple[int, ...]
    max_abs_err_sampled: float
    regions: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()  # 5 regions for dyadic5
    c2_lo: tuple[int, ...] = ()
    c2_hi: tuple[int, ...] = ()
    regions_c2: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class CompiledInvSqrt:
    """Compiled reversible circuit, register map, Kickmix text, and exact stats."""

    config: InvSqrtConfig
    table: OctaveTable
    circuit: cirq.Circuit
    registers: dict[str, list[cirq.LineQubit]]
    kmx_text: str
    stats: kmx.KmxStats

    @property
    def vqcc_cost(self) -> float:
        return kmx.invsqrt_cost(
            self.stats.num_qubits,
            self.stats.ccx_count + self.stats.ccz_count + self.stats.cswap_count,
            self.stats.t_count,
        )


def _truncated_prod_int_scaled(
    coeff_int: int,
    u_int: int,
    in_frac_bits: int,
    coeff_frac_bits: int,
    coeff_bits: int,
    dst_frac_bits: int,
    dst_bits: int,
    u_drop: int,
    u_raw: int,
) -> int:
    """Exact integer value subtracted from `dst` by the hardware partial-product loop."""
    shift_base = in_frac_bits + coeff_frac_bits - dst_frac_bits
    total = 0
    for k in range(u_drop, u_raw):
        if not ((u_int >> k) & 1):
            continue
        rshift = max(0, shift_base - k)
        pos = max(0, k - shift_base)
        if rshift >= coeff_bits or pos >= dst_bits:
            continue
        total += (coeff_int >> rshift) << pos
    return total


def _truncated_prod_vec(
    coeff: int | np.ndarray,
    u_samples: np.ndarray,
    in_frac_bits: int,
    coeff_frac_bits: int,
    coeff_bits: int,
    dst_frac_bits: int,
    dst_bits: int,
    u_drop: int,
    u_raw: int,
) -> np.ndarray:
    """Vectorized hardware-exact partial-product accumulation over `u_samples`."""
    shift_base = in_frac_bits + coeff_frac_bits - dst_frac_bits
    total = np.zeros(len(u_samples), dtype=np.int64)
    for k in range(u_drop, u_raw):
        rshift = max(0, shift_base - k)
        pos = max(0, k - shift_base)
        if rshift >= coeff_bits or pos >= dst_bits:
            continue
        term = (coeff >> rshift) << pos
        total += ((u_samples >> k) & 1) * term
    return total


def _truncated_prod_int(c1_int: int, u_int: int, cfg: InvSqrtConfig) -> int:
    """Exact integer value subtracted from `acc` by the hardware partial-product loop."""
    return _truncated_prod_int_scaled(
        coeff_int=c1_int,
        u_int=u_int,
        in_frac_bits=cfg.in_frac_bits,
        coeff_frac_bits=cfg.eff_c1_frac_bits,
        coeff_bits=cfg.c1_bits,
        dst_frac_bits=cfg.work_frac_bits,
        dst_bits=cfg.work_bits,
        u_drop=cfg.u_drop_bits,
        u_raw=cfg.u_raw_bits,
    )


def _dyadic5_specs(f: int, a: int) -> list[tuple[int, int, int]]:
    """Return `(base_int, n_bins, width_int)` for the 5 binary-aligned regions on [1, 4)."""
    half_unit = 1 << (f - 1)
    return [
        (2 * half_unit, 1 << (a - 2), 1 << (f - a + 1)),  # [1.0, 1.5)
        (3 * half_unit, 1 << (a - 3), 1 << (f - a + 2)),  # [1.5, 2.0)
        (4 * half_unit, 1 << (a - 3), 1 << (f - a + 2)),  # [2.0, 2.5)
        (5 * half_unit, 1 << (a - 4), 1 << (f - a + 3)),  # [2.5, 3.0)
        (6 * half_unit, 1 << (a - 3), 1 << (f - a + 3)),  # [3.0, 4.0)
    ]


def eval_table_int(x_int: int, table: OctaveTable) -> int:
    """Reference integer output y_int in [0, 2^out_bits) matching the compiled circuit."""
    cfg = table.config
    f = cfg.in_frac_bits
    a = cfg.addr_bits
    c2_int = 0
    if cfg.binning == "dyadic5":
        b_hi = (x_int >> (f + 1)) & 1
        b_mid = (x_int >> f) & 1
        b_frac = (x_int >> (f - 1)) & 1
        if b_hi == 0:
            reg_i = 0 if b_frac == 0 else 1
        elif b_mid == 0:
            reg_i = 2 if b_frac == 0 else 3
        else:
            reg_i = 4
        base_int, _, w_int = _dyadic5_specs(f, a)[reg_i]
        rel = x_int - base_int
        shift = w_int.bit_length() - 1
        idx = rel >> shift
        u_int = rel & (w_int - 1)
        c0_int = table.regions[reg_i][0][idx]
        c1_int = table.regions[reg_i][1][idx]
        if cfg.degree == 2:
            c2_int = table.regions_c2[reg_i][idx]
    else:
        hi_oct = (x_int >> (f + 1)) & 1
        if hi_oct == 0:
            idx = (x_int >> (f - a + 1)) & ((1 << (a - 1)) - 1)
            u_int = x_int & ((1 << (f - a + 1)) - 1)
            c0_int = table.c0_lo[idx]
            c1_int = table.c1_lo[idx]
            if cfg.degree == 2:
                c2_int = table.c2_lo[idx]
        else:
            idx = (x_int >> (f - a + 2)) & ((1 << (a - 1)) - 1)
            u_int = x_int & ((1 << (f - a + 2)) - 1)
            c0_int = table.c0_hi[idx]
            c1_int = table.c1_hi[idx]
            if cfg.degree == 2:
                c2_int = table.c2_hi[idx]
    c1_eff = c1_int
    if cfg.degree == 2:
        sub2 = _truncated_prod_int_scaled(
            coeff_int=c2_int,
            u_int=u_int,
            in_frac_bits=f,
            coeff_frac_bits=cfg.eff_c2_frac_bits,
            coeff_bits=cfg.c2_bits,
            dst_frac_bits=cfg.eff_c1_frac_bits,
            dst_bits=cfg.c1_bits,
            u_drop=cfg.eff_u2_drop_bits,
            u_raw=cfg.u_raw_bits,
        )
        c1_eff = (c1_int - sub2) & ((1 << cfg.c1_bits) - 1)
    sub1 = _truncated_prod_int(c1_eff, u_int, cfg)
    acc = (c0_int - sub1) & ((1 << cfg.work_bits) - 1)
    return acc >> cfg.guard_bits


def _fit_bin_compact(
    lo_int: int,
    width_int: int,
    cfg: InvSqrtConfig,
    best_c0: int,
    best_c1: int,
    best_c2: int,
    best_err: float,
    compact_cap: int,
    err_budget: float,
    out_scale: float,
    samples_per_bin: int = 64,
) -> tuple[int, int, int, float]:
    """Try keeping c0 <= 2^wf - 1 so compile_invsqrt shrinks acc_bits from wf to wf - 1."""
    f = cfg.in_frac_bits
    wf = cfg.work_frac_bits
    c0_offset = 1 << (wf - 1)
    c1_max = (1 << cfg.c1_bits) - 1
    c2_max = (1 << cfg.c2_bits) - 1
    step_span = max(2, 1 << cfg.guard_bits)

    if samples_per_bin <= 32:
        sample_cap = max(256, samples_per_bin * 16)
        u_dense = (
            np.arange(width_int, dtype=np.int64)
            if width_int <= sample_cap
            else np.unique(np.round(np.linspace(0, width_int - 1, sample_cap)).astype(np.int64))
        )
    elif width_int <= 131_072:
        u_dense = np.arange(width_int, dtype=np.int64)
    else:
        u_dense = np.unique(np.round(np.linspace(0, width_int - 1, 16_384)).astype(np.int64))
    ys = 1.0 / np.sqrt((lo_int + u_dense) / float(1 << f))

    c2_vals = (
        sorted({min(c2_max, max(0, best_c2 + dc2)) for dc2 in range(-4, 5)})
        if cfg.degree == 2
        else (0,)
    )
    comp_best = (float("inf"), best_c0, best_c1, best_c2)
    for cand_c2 in c2_vals:
        subs2 = (
            _truncated_prod_vec(
                cand_c2,
                u_dense,
                f,
                cfg.eff_c2_frac_bits,
                cfg.c2_bits,
                cfg.eff_c1_frac_bits,
                cfg.c1_bits,
                cfg.eff_u2_drop_bits,
                cfg.u_raw_bits,
            )
            if cfg.degree == 2
            else None
        )
        min_c1 = int(subs2.max()) if subs2 is not None else 0
        for dc1 in range(-18, 2):
            cand_c1 = best_c1 + dc1
            if cand_c1 < min_c1 or cand_c1 > c1_max:
                continue
            c1_eff: int | np.ndarray = (cand_c1 - subs2) if subs2 is not None else cand_c1
            subs = _truncated_prod_vec(
                c1_eff,
                u_dense,
                f,
                cfg.eff_c1_frac_bits,
                cfg.c1_bits,
                wf,
                cfg.work_bits,
                cfg.u_drop_bits,
                cfg.u_raw_bits,
            )
            c0_lo_bound = int(subs.max()) + c0_offset
            lo_try = max(c0_lo_bound, compact_cap - step_span)
            if lo_try > compact_cap:
                continue
            for cand_c0 in range(lo_try, compact_cap + 1):
                err = float(np.max(np.abs(((cand_c0 - subs) >> cfg.guard_bits) / out_scale - ys)))
                if err < comp_best[0]:
                    comp_best = (err, cand_c0, cand_c1, cand_c2)
                    if err <= 0.5 * err_budget:
                        return cand_c0, cand_c1, cand_c2, err
    if comp_best[0] <= err_budget:
        return comp_best[1], comp_best[2], comp_best[3], comp_best[0]
    return best_c0, best_c1, best_c2, best_err


def _fit_bin(
    lo_int: int,
    width_int: int,
    cfg: InvSqrtConfig,
    samples_per_bin: int,
    max_allowed_err: float | None = None,
) -> tuple[int, int, int, float]:
    """Fit bias-compensated unsigned (c0_int, c1_int, c2_int) minimizing max error on a bin."""
    f = cfg.in_frac_bits
    wf = cfg.work_frac_bits
    of = cfg.out_frac_bits
    c1_scale = 1 << cfg.eff_c1_frac_bits
    c1_max = (1 << cfg.c1_bits) - 1
    c2_scale = 1 << cfg.eff_c2_frac_bits
    c2_max = (1 << cfg.c2_bits) - 1
    c0_offset = 1 << (wf - 1)  # 0.5 in work_frac_bits (since 1/sqrt(x) > 0.5 on [1, 4))
    acc_max = min((1 << cfg.work_bits) - 1, c0_offset + (1 << wf) - 1)
    half_ulp = (1 << (cfg.guard_bits - 1)) if cfg.guard_bits > 0 else 0

    lo = lo_int / (1 << f)
    hi = (lo_int + width_int - 1) / (1 << f)
    c2_init = 0
    if width_int <= 1:
        slope_mag = 0.0
    elif cfg.degree == 1 or width_int <= 2:
        # Chebyshev degree-1 nodes on [lo, hi] for linear minimax slope.
        mid = 0.5 * (lo + hi)
        rad = 0.5 * (hi - lo)
        x0 = mid - rad * math.cos(math.pi / 4.0)
        x1 = mid + rad * math.cos(math.pi / 4.0)
        slope = (1.0 / math.sqrt(x1) - 1.0 / math.sqrt(x0)) / (x1 - x0)
        slope_mag = max(0.0, -slope)
    else:
        # Chebyshev 3-node quadratic interpolant on [lo, hi] expanded around x = lo:
        # f(lo + u) ~ c0 - (|c1| - c2 * u) * u.
        mid = 0.5 * (lo + hi)
        rad = 0.5 * (hi - lo)
        s3 = 0.5 * math.sqrt(3.0)
        x0 = mid - rad * s3
        x1 = mid
        x2 = mid + rad * s3
        y0, y1, y2 = 1.0 / math.sqrt(x0), 1.0 / math.sqrt(x1), 1.0 / math.sqrt(x2)
        d01 = (y1 - y0) / (x1 - x0)
        d12 = (y2 - y1) / (x2 - x1)
        a2 = (d12 - d01) / (x2 - x0)
        p_prime_lo = d01 + a2 * (2.0 * lo - x0 - x1)
        slope_mag = max(0.0, -p_prime_lo)
        c2_init = min(c2_max, max(0, round(max(0.0, a2) * c2_scale)))

    c1_int = min(c1_max, max(0, round(slope_mag * c1_scale)))

    # Sample exact fixed-point grid points inside the bin (exhaustive when small).
    if width_int <= samples_per_bin:
        u_samples = np.arange(width_int, dtype=np.int64)
    else:
        lin = np.round(np.linspace(0, width_int - 1, samples_per_bin)).astype(np.int64)
        extra_chunks = [lin]
        # Preserve smooth interior grid while adding u_drop & u2_drop sawtooth corners
        # (both end-of-step `| m` and start+carry `(u & ~m2) | m1p`, e.g. catching `...03` steps).
        m1 = (1 << max(1, cfg.u_drop_bits)) - 1
        m1p = (1 << min(cfg.u_drop_bits + 1, width_int.bit_length() - 1)) - 1
        sub_lin = lin[::2]
        if 0 < m1 < width_int:
            extra_chunks.append(sub_lin & ~m1)
            extra_chunks.append(np.minimum(width_int - 1, sub_lin | m1))
        if 0 < m1p < width_int and m1p != m1:
            extra_chunks.append(sub_lin & ~m1p)
            extra_chunks.append(np.minimum(width_int - 1, sub_lin | m1p))
        if cfg.degree == 2 and cfg.eff_u2_drop_bits > cfg.u_drop_bits + 1:
            u2d = min(cfg.eff_u2_drop_bits, width_int.bit_length() - 1)
            m2 = (1 << u2d) - 1
            if 0 < m2 < width_int:
                base2 = sub_lin & ~m2
                extra_chunks.append(base2)
                extra_chunks.append(np.minimum(width_int - 1, sub_lin | m2))
                if m1p > 0:
                    extra_chunks.append(np.minimum(width_int - 1, base2 | min(m2, m1p)))
        # Include max-popcount (2^j - 1), complement, and single-bit masks for extrema of truncation bias.
        top_mask = width_int - 1
        masks: list[int] = []
        for j in range(1, width_int.bit_length()):
            m = (1 << j) - 1
            if m < width_int:
                masks.extend((m, top_mask ^ m))
            p = 1 << (j - 1)
            if p < width_int:
                masks.append(p)
        if masks:
            extra_chunks.append(np.array(masks, dtype=np.int64))
        u_samples = np.unique(np.concatenate(extra_chunks))

    u_flt = u_samples / float(1 << f)
    du = u_flt - float(u_flt.mean())
    du_norm = float(np.dot(du, du))
    xs = (lo_int + u_samples) / float(1 << f)
    ys = 1.0 / np.sqrt(xs)
    out_scale = float(1 << of)
    step_span = max(2, 1 << cfg.guard_bits)

    c2_cands = (
        sorted({min(c2_max, max(0, c2_init + dc2)) for dc2 in (-2, -1, 0, 1, 2)})
        if cfg.degree == 2
        else (0,)
    )
    dc1_offsets = (-2, -1, 0, 1, 2) if cfg.degree == 2 else (-1, 0, 1)

    best_c0 = 0
    best_c1 = c1_int
    best_c2 = c2_init
    best_err = float("inf")
    for cand_c2 in c2_cands:
        if cfg.degree == 2:
            subs2 = _truncated_prod_vec(
                cand_c2,
                u_samples,
                f,
                cfg.eff_c2_frac_bits,
                cfg.c2_bits,
                cfg.eff_c1_frac_bits,
                cfg.c1_bits,
                cfg.eff_u2_drop_bits,
                cfg.u_raw_bits,
            )
            min_c1 = int(subs2.max())
            if min_c1 > c1_max:
                continue
            if du_norm > 0.0:
                # Re-center c1 around exact residual ys - sub2*u to absorb sub2 truncation bias.
                y_eff = ys - (subs2 / float(c1_scale)) * u_flt
                slope_comp = float(np.dot(du, y_eff - float(y_eff.mean()))) / du_norm
                c1_base = min(c1_max, max(min_c1, round(max(0.0, -slope_comp) * c1_scale)))
            else:
                c1_base = max(min_c1, c1_int)
        else:
            subs2 = None
            min_c1 = 0
            c1_base = c1_int

        c1_cands = sorted({min(c1_max, max(min_c1, c1_base + dc1)) for dc1 in dc1_offsets})
        for cand_c1 in c1_cands:
            c1_eff: int | np.ndarray = (cand_c1 - subs2) if subs2 is not None else cand_c1
            subs = _truncated_prod_vec(
                c1_eff,
                u_samples,
                f,
                cfg.eff_c1_frac_bits,
                cfg.c1_bits,
                wf,
                cfg.work_bits,
                cfg.u_drop_bits,
                cfg.u_raw_bits,
            )
            # Ideal c0_int[u] so (c0_int - sub) / 2^wf == y(x), plus rounding half-ULP.
            target_c0 = ys * float(1 << wf) + subs + half_ulp
            c0_center = int(round(0.5 * (float(target_c0.min()) + float(target_c0.max()))))
            c0_lo_bound = int(subs.max()) + c0_offset  # guarantees acc - 0.5 >= 0 (no underflow)
            c0_init = min(acc_max, max(c0_lo_bound, c0_center))

            lo_try = max(c0_lo_bound, c0_init - step_span)
            hi_try = min(acc_max, c0_init + step_span)
            for cand_c0 in range(lo_try, hi_try + 1):
                y_hat = ((cand_c0 - subs) >> cfg.guard_bits) / out_scale
                err = float(np.max(np.abs(y_hat - ys)))
                if err < best_err:
                    best_err = err
                    best_c0 = cand_c0
                    best_c1 = cand_c1
                    best_c2 = cand_c2

    compact_cap = (1 << wf) - 1
    if cfg.compact_acc and best_c0 > compact_cap:
        base_budget = 2.0 ** (-of)
        err_budget = (
            base_budget if max_allowed_err is None else min(base_budget, max_allowed_err)
        )
        return _fit_bin_compact(
            lo_int,
            width_int,
            cfg,
            best_c0,
            best_c1,
            best_c2,
            best_err,
            compact_cap,
            err_budget,
            out_scale,
            samples_per_bin,
        )

    return best_c0, best_c1, best_c2, best_err


def build_octave_table(
    cfg: InvSqrtConfig,
    samples_per_bin: int = 64,
    max_allowed_err: float | None = None,
) -> OctaveTable:
    """Build bias-compensated octave or dyadic5 integer coefficient tables on [1, 4)."""
    f = cfg.in_frac_bits
    a = cfg.addr_bits
    if cfg.binning == "dyadic5":
        regions: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        regions_c2: list[tuple[int, ...]] = []
        max_err = 0.0
        for base_int, n_bins, w_int in _dyadic5_specs(f, a):
            c0_r: list[int] = []
            c1_r: list[int] = []
            c2_r: list[int] = []
            for i in range(n_bins):
                c0, c1, c2, err = _fit_bin(
                    base_int + i * w_int, w_int, cfg, samples_per_bin, max_allowed_err
                )
                c0_r.append(c0)
                c1_r.append(c1)
                if cfg.degree == 2:
                    c2_r.append(c2)
                if err > max_err:
                    max_err = err
                    if max_allowed_err is not None and max_err > max_allowed_err:
                        return OctaveTable(
                            config=cfg, c0_lo=(), c1_lo=(), c0_hi=(), c1_hi=(),
                            max_abs_err_sampled=max_err,
                        )
            regions.append((tuple(c0_r), tuple(c1_r)))
            if cfg.degree == 2:
                regions_c2.append(tuple(c2_r))
        return OctaveTable(
            config=cfg,
            c0_lo=(),
            c1_lo=(),
            c0_hi=(),
            c1_hi=(),
            max_abs_err_sampled=max_err,
            regions=tuple(regions),
            regions_c2=tuple(regions_c2),
        )

    half = 1 << (a - 1)
    w_lo = 1 << (f - a + 1)
    w_hi = 1 << (f - a + 2)

    c0_lo: list[int] = []
    c1_lo: list[int] = []
    c2_lo: list[int] = []
    c0_hi: list[int] = []
    c1_hi: list[int] = []
    c2_hi: list[int] = []
    max_err = 0.0

    base_lo = 1 << f
    for i in range(half):
        c0, c1, c2, err = _fit_bin(
            base_lo + i * w_lo, w_lo, cfg, samples_per_bin, max_allowed_err
        )
        c0_lo.append(c0)
        c1_lo.append(c1)
        if cfg.degree == 2:
            c2_lo.append(c2)
        if err > max_err:
            max_err = err
            if max_allowed_err is not None and max_err > max_allowed_err:
                return OctaveTable(
                    config=cfg, c0_lo=(), c1_lo=(), c0_hi=(), c1_hi=(),
                    max_abs_err_sampled=max_err,
                )

    base_hi = 1 << (f + 1)
    for i in range(half):
        c0, c1, c2, err = _fit_bin(
            base_hi + i * w_hi, w_hi, cfg, samples_per_bin, max_allowed_err
        )
        c0_hi.append(c0)
        c1_hi.append(c1)
        if cfg.degree == 2:
            c2_hi.append(c2)
        if err > max_err:
            max_err = err
            if max_allowed_err is not None and max_err > max_allowed_err:
                return OctaveTable(
                    config=cfg, c0_lo=(), c1_lo=(), c0_hi=(), c1_hi=(),
                    max_abs_err_sampled=max_err,
                )

    return OctaveTable(
        config=cfg,
        c0_lo=tuple(c0_lo),
        c1_lo=tuple(c1_lo),
        c0_hi=tuple(c0_hi),
        c1_hi=tuple(c1_hi),
        max_abs_err_sampled=max_err,
        c2_lo=tuple(c2_lo),
        c2_hi=tuple(c2_hi),
    )


def _emit_unary_qrom(
    ops: list[cirq.Operation],
    ctrl: cirq.Qid,
    addr: Sequence[cirq.Qid],  # LSB..MSB
    anc: Sequence[cirq.Qid],   # len >= len(addr), clean |0>
    targets: Sequence[cirq.Qid],
    values: Sequence[int],
) -> None:
    """Babbush unary-iteration QROM controlled on `ctrl`, returning `anc` to |0>.

    Applies XOR of `values[idx]` into `targets` when `ctrl == 1` (treating indices
    `>= len(values)` as 0). Factors bits shared by sibling leaves onto their parent
    control to save CX gates, and skips all-zero subtrees (0 CCX for sparse/trimmed tails).
    """
    m = len(addr)
    if m == 0:
        if values and values[0]:
            for bit_i, tq in enumerate(targets):
                if (values[0] >> bit_i) & 1:
                    ops.append(cirq.CX(ctrl, tq))
        return

    n_full = 1 << m
    vals = list(values[:n_full]) + [0] * max(0, n_full - len(values))

    def _xor_word(c: cirq.Qid, word: int) -> None:
        w = word
        while w:
            lsb = w & -w
            bit_i = lsb.bit_length() - 1
            ops.append(cirq.CX(c, targets[bit_i]))
            w ^= lsb

    def _recurse(parent: cirq.Qid, level: int, base_idx: int) -> None:
        # level counts from m-1 (MSB of addr) down to 0 (LSB of addr).
        span = 2 << level
        end_idx = base_idx + span
        common = vals[base_idx]
        or_all = vals[base_idx]
        for idx in range(base_idx + 1, end_idx):
            v = vals[idx]
            common &= v
            or_all |= v
        if or_all == 0:
            return
        if common:
            _xor_word(parent, common)
            if common == or_all:
                return
            for idx in range(base_idx, end_idx):
                vals[idx] ^= common

        aq = addr[level]
        cur = anc[level]
        if level == 0:
            d0 = vals[base_idx]
            d1 = vals[base_idx + 1]
            if d0 and not d1:
                ops.append(cirq.X(aq))
                ops.append(cirq.CCX(parent, aq, cur))
                _xor_word(cur, d0)
                ops.append(cirq.CCX(parent, aq, cur))
                ops.append(cirq.X(aq))
                return
            if d1 and not d0:
                ops.append(cirq.CCX(parent, aq, cur))
                _xor_word(cur, d1)
                ops.append(cirq.CCX(parent, aq, cur))
                return
            ops.append(cirq.X(aq))
            ops.append(cirq.CCX(parent, aq, cur))
            _xor_word(cur, d0)
            ops.append(cirq.CX(parent, cur))
            _xor_word(cur, d1)
            ops.append(cirq.X(aq))
            ops.append(cirq.CCX(parent, aq, cur))
            return

        half = 1 << level
        mid_idx = base_idx + half
        has_l = any(vals[base_idx:mid_idx])
        has_r = any(vals[mid_idx:end_idx])
        if has_l and not has_r:
            ops.append(cirq.X(aq))
            ops.append(cirq.CCX(parent, aq, cur))
            _recurse(cur, level - 1, base_idx)
            ops.append(cirq.CCX(parent, aq, cur))
            ops.append(cirq.X(aq))
            return
        if has_r and not has_l:
            ops.append(cirq.CCX(parent, aq, cur))
            _recurse(cur, level - 1, mid_idx)
            ops.append(cirq.CCX(parent, aq, cur))
            return
        ops.append(cirq.X(aq))
        ops.append(cirq.CCX(parent, aq, cur))
        _recurse(cur, level - 1, base_idx)
        ops.append(cirq.CX(parent, cur))
        _recurse(cur, level - 1, mid_idx)
        ops.append(cirq.X(aq))
        ops.append(cirq.CCX(parent, aq, cur))

    _recurse(ctrl, m - 1, 0)


@lru_cache(maxsize=None)
def _tiled_inc_plan(r: int, p: int) -> tuple[int, int]:
    """Return `(min_ccx, chunk_c)` for clean-ancilla `r`-bit increment with `p` ancillas.

    Uses flat chain (`chunk_c = -1`) when `p >= r - 2` (`2r - 3` CCX, saving 1 ancilla
    over the naive `r - 1` chain via a 2-bit tail `CCX+CX`). Otherwise picks a chunk
    size `c` that computes `c_mid = cin & AND(hi[:c])`, frees `c - 1` ancillas, and
    recurses on `hi[c:]` with `p - 1` ancillas (triangular reach `p*(p+1)/2 + 2`).
    """
    if r <= 1:
        return 0, 0
    if r == 2:
        return 1, 0
    if p >= r - 2:
        return 2 * r - 3, -1
    if p < 1:
        return 10**9, 0
    best_cost = 10**9
    best_c = 0
    for c in range(1, min(p, r - 2) + 1):
        sub_cost, _ = _tiled_inc_plan(r - c, p - 1)
        if sub_cost >= 10**9:
            continue
        cost = 2 * c + 2 * (c - 1) + sub_cost
        if cost < best_cost:
            best_cost = cost
            best_c = c
    return best_cost, best_c


def _emit_propagate_carry(
    ops: list[cirq.Operation],
    cin: cirq.Qid,
    hi: Sequence[cirq.Qid],
    anc: Sequence[cirq.Qid],
) -> None:
    """In-place `hi += cin (mod 2^len(hi))` with triangular-tiled clean `anc` reuse."""
    r = len(hi)
    if r == 0:
        return
    if r == 1:
        ops.append(cirq.CX(cin, hi[0]))
        return
    if r == 2:
        ops.append(cirq.CCX(cin, hi[0], hi[1]))
        ops.append(cirq.CX(cin, hi[0]))
        return

    p = len(anc)
    cost, c = _tiled_inc_plan(r, p)
    if cost >= 10**9:
        raise ValueError(f"Insufficient clean ancillas p={p} for r={r}-bit increment")

    if c == -1:
        # Flat ripple chain using r - 2 ancillas + 2-bit CCX/CX tail (exact 2r - 3 CCX).
        ops.append(cirq.CCX(cin, hi[0], anc[0]))
        for j in range(1, r - 2):
            ops.append(cirq.CCX(anc[j - 1], hi[j], anc[j]))
        ops.append(cirq.CCX(anc[r - 3], hi[r - 2], hi[r - 1]))
        ops.append(cirq.CX(anc[r - 3], hi[r - 2]))
        for j in range(r - 3, 0, -1):
            ops.append(cirq.CCX(anc[j - 1], hi[j], anc[j]))
            ops.append(cirq.CX(anc[j - 1], hi[j]))
        ops.append(cirq.CCX(cin, hi[0], anc[0]))
        ops.append(cirq.CX(cin, hi[0]))
        return

    # Tiled chunk of size c: compute carry-out into anc[c-1], uncompute prefix to reuse p-1 ancillas.
    ops.append(cirq.CCX(cin, hi[0], anc[0]))
    for j in range(1, c):
        ops.append(cirq.CCX(anc[j - 1], hi[j], anc[j]))
    for j in range(c - 2, 0, -1):
        ops.append(cirq.CCX(anc[j - 1], hi[j], anc[j]))
    if c >= 2:
        ops.append(cirq.CCX(cin, hi[0], anc[0]))

    free_anc = list(anc[: c - 1]) + list(anc[c:])
    _emit_propagate_carry(ops, anc[c - 1], hi[c:], free_anc)

    if c >= 2:
        ops.append(cirq.CCX(cin, hi[0], anc[0]))
    for j in range(1, c - 1):
        ops.append(cirq.CCX(anc[j - 1], hi[j], anc[j]))
    for j in range(c - 1, 0, -1):
        ops.append(cirq.CCX(anc[j - 1], hi[j], anc[j]))
        ops.append(cirq.CX(anc[j - 1], hi[j]))
    ops.append(cirq.CCX(cin, hi[0], anc[0]))
    ops.append(cirq.CX(cin, hi[0]))


def _emit_controlled_cuccaro_add(
    ops: list[cirq.Operation],
    ctrl: cirq.Qid | None,
    a: Sequence[cirq.Qid],
    b: Sequence[cirq.Qid],
    z: cirq.Qid,
    carry_anc: Sequence[cirq.Qid],
) -> None:
    """Zero-mask `if ctrl: b += a` (`ctrl=None` for uncontrolled 2-CCX/bit `b += a`).

    Uses standard Cuccaro `MAJ` forward, then 2-CCX controlled `cUMA` (or 1-CCX `UMA`
    when `ctrl is None`) backward with zero mask register.
    """
    na = len(a)
    nb = len(b)
    if na == 0 or nb == 0:
        return
    if nb == 1:
        if ctrl is None:
            ops.append(cirq.CX(a[0], b[0]))
        else:
            ops.append(cirq.CCX(ctrl, a[0], b[0]))
        return

    def maj(c: cirq.Qid, bi: cirq.Qid, ai: cirq.Qid) -> None:
        ops.append(cirq.CX(ai, bi))
        ops.append(cirq.CX(ai, c))
        ops.append(cirq.CCX(c, bi, ai))

    def c_uma(c: cirq.Qid, bi: cirq.Qid, ai: cirq.Qid) -> None:
        ops.append(cirq.CCX(c, bi, ai))
        if ctrl is None:
            ops.append(cirq.CX(c, bi))
        else:
            ops.append(cirq.CCX(ctrl, c, bi))
        ops.append(cirq.CX(ai, c))
        ops.append(cirq.CX(ai, bi))

    if na == nb:
        maj(z, b[0], a[0])
        for i in range(1, na - 1):
            maj(a[i - 1], b[i], a[i])
        if ctrl is None:
            ops.append(cirq.CX(a[na - 1], b[na - 1]))
            ops.append(cirq.CX(a[na - 2], b[na - 1]))
        else:
            ops.append(cirq.CX(a[na - 1], a[na - 2]))
            ops.append(cirq.CCX(ctrl, a[na - 2], b[na - 1]))
            ops.append(cirq.CX(a[na - 1], a[na - 2]))
        for i in range(na - 2, 0, -1):
            c_uma(a[i - 1], b[i], a[i])
        c_uma(z, b[0], a[0])
        return

    # na < nb: full MAJ on a[0..na-1], gate carry a[na-1] with ctrl, propagate, then cUMA.
    maj(z, b[0], a[0])
    for i in range(1, na):
        maj(a[i - 1], b[i], a[i])
    r = nb - na
    if r == 1:
        if ctrl is None:
            ops.append(cirq.CX(a[na - 1], b[na]))
        else:
            ops.append(cirq.CCX(ctrl, a[na - 1], b[na]))
    else:
        if ctrl is None:
            _emit_propagate_carry(ops, a[na - 1], b[na:nb], carry_anc)
        else:
            c_gate = carry_anc[0]
            ops.append(cirq.CCX(ctrl, a[na - 1], c_gate))
            _emit_propagate_carry(ops, c_gate, b[na:nb], carry_anc[1:])
            ops.append(cirq.CCX(ctrl, a[na - 1], c_gate))
    for i in range(na - 1, 0, -1):
        c_uma(a[i - 1], b[i], a[i])
    c_uma(z, b[0], a[0])


def _emit_dyadic5_u1(
    ops: list[cirq.Operation],
    x_msb: cirq.Qid,
    x_frac: cirq.Qid,
    xk1: cirq.Qid,
    dst: cirq.Qid,
    t0: cirq.Qid,
) -> None:
    """Self-inverse toggle `dst ^= xk1 & (x in [1.5, 4))` (3 CCX, restores `t0`)."""
    ops.append(cirq.X(x_msb))
    ops.append(cirq.X(x_frac))
    ops.append(cirq.CCX(x_msb, x_frac, t0))
    ops.append(cirq.CX(xk1, dst))
    ops.append(cirq.CCX(t0, xk1, dst))
    ops.append(cirq.CCX(x_msb, x_frac, t0))
    ops.append(cirq.X(x_frac))
    ops.append(cirq.X(x_msb))


def _emit_dyadic5_u2(
    ops: list[cirq.Operation],
    x_msb: cirq.Qid,
    x_mid: cirq.Qid,
    x_frac: cirq.Qid,
    xk2: cirq.Qid,
    dst: cirq.Qid,
    t0: cirq.Qid,
    t1: cirq.Qid,
) -> None:
    """Self-inverse toggle `dst ^= xk2 & (x in [2.5, 4))` (5 CCX, restores `t0`, `t1`)."""
    ops.append(cirq.X(x_mid))
    ops.append(cirq.X(x_frac))
    ops.append(cirq.CCX(x_mid, x_frac, t0))
    ops.append(cirq.X(t0))
    ops.append(cirq.CCX(x_msb, t0, t1))
    ops.append(cirq.CCX(t1, xk2, dst))
    ops.append(cirq.CCX(x_msb, t0, t1))
    ops.append(cirq.X(t0))
    ops.append(cirq.CCX(x_mid, x_frac, t0))
    ops.append(cirq.X(x_frac))
    ops.append(cirq.X(x_mid))


def _batch_sum_width(
    cfg: InvSqrtConfig,
    w_coeff: int,
    coeff_frac_bits: int,
    w_dst: int,
    dst_frac_bits: int,
    u_drop: int,
    batch_len: int,
) -> tuple[int, list[int]] | None:
    """Return `(w_s, w_ks)` for prefix batch `u_drop..u_drop+batch_len-1`, or None if invalid."""
    if batch_len < 2 or u_drop + batch_len > cfg.u_raw_bits:
        return None
    f = cfg.in_frac_bits
    k1 = f - cfg.addr_bits + 1
    shift_base = f + coeff_frac_bits - dst_frac_bits
    w_ks: list[int] = []
    for j in range(batch_len):
        k = u_drop + j
        if k >= k1 or k > shift_base:
            return None
        rshift = shift_base - k
        if rshift >= w_coeff:
            return None
        w_ks.append(min(w_coeff - rshift, w_dst))
    max_sum = sum((1 << w_k) - 1 for w_k in w_ks)
    w_s = max_sum.bit_length()
    if w_s < 2 or w_s > w_dst:
        return None
    return w_s, w_ks


def _emit_subtract_prod_scaled(
    ops: list[cirq.Operation],
    x_reg: Sequence[cirq.Qid],
    coeff_reg: Sequence[cirq.Qid],
    dst_reg: Sequence[cirq.Qid],
    anc_pool: Sequence[cirq.Qid],
    cfg: InvSqrtConfig,
    coeff_frac_bits: int,
    dst_frac_bits: int,
    u_drop: int,
    batch_len: int = 0,
) -> None:
    """In-place `dst_reg -= trunc_prod(coeff_reg, u) (mod 2^len(dst_reg))` borrowing `anc_pool[-1]`."""
    f = cfg.in_frac_bits
    a = cfg.addr_bits
    shift_base = f + coeff_frac_bits - dst_frac_bits
    w_coeff = len(coeff_reg)
    w_dst = len(dst_reg)
    z = anc_pool[0]
    k1 = f - a + 1
    k2 = k1 + 1
    x_msb = x_reg[f + 1]

    # Two's complement: dst - sum(t_k) = ~((~dst) + sum(t_k)).
    for q in dst_reg:
        ops.append(cirq.X(q))

    k_start = u_drop
    if batch_len >= 2:
        binfo = _batch_sum_width(cfg, w_coeff, coeff_frac_bits, w_dst, dst_frac_bits, u_drop, batch_len)
        assert binfo is not None
        w_s, w_ks = binfo
        s_reg = anc_pool[:w_s]
        rem_pool = anc_pool[w_s:]
        build_ops: list[cirq.Operation] = []
        rshift0 = shift_base - u_drop
        for bi in range(w_ks[0]):
            build_ops.append(cirq.CCX(x_reg[u_drop], coeff_reg[rshift0 + bi], s_reg[bi]))
        run_max = (1 << w_ks[0]) - 1
        for j in range(1, batch_len):
            k = u_drop + j
            rs_j = shift_base - k
            run_max += (1 << w_ks[j]) - 1
            nb_j = min(w_s, max(w_ks[j], run_max.bit_length()))
            _emit_controlled_cuccaro_add(
                build_ops,
                x_reg[k],
                coeff_reg[rs_j : rs_j + w_ks[j]],
                s_reg[:nb_j],
                rem_pool[0],
                rem_pool[1:],
            )
        ops.extend(build_ops)
        _emit_controlled_cuccaro_add(ops, None, s_reg, dst_reg, rem_pool[0], rem_pool[1:])
        ops.extend(reversed(build_ops))
        k_start += batch_len

    for k in range(k_start, cfg.u_raw_bits):
        rshift = max(0, shift_base - k)
        pos = max(0, k - shift_base)
        if rshift >= w_coeff or pos >= w_dst:
            continue
        w_k = min(w_coeff - rshift, w_dst - pos)
        if cfg.binning == "dyadic5" and k == k1:
            u_tmp = anc_pool[-1]
            _emit_dyadic5_u1(ops, x_msb, x_reg[f - 1], x_reg[k1], u_tmp, anc_pool[0])
            _emit_controlled_cuccaro_add(
                ops, u_tmp, coeff_reg[rshift : rshift + w_k], dst_reg[pos:w_dst], z, anc_pool[1:-1]
            )
            _emit_dyadic5_u1(ops, x_msb, x_reg[f - 1], x_reg[k1], u_tmp, anc_pool[0])
        elif cfg.binning == "dyadic5" and k == k2:
            u_tmp = anc_pool[-1]
            _emit_dyadic5_u2(
                ops, x_msb, x_reg[f], x_reg[f - 1], x_reg[k2], u_tmp, anc_pool[0], anc_pool[1]
            )
            _emit_controlled_cuccaro_add(
                ops, u_tmp, coeff_reg[rshift : rshift + w_k], dst_reg[pos:w_dst], z, anc_pool[1:-1]
            )
            _emit_dyadic5_u2(
                ops, x_msb, x_reg[f], x_reg[f - 1], x_reg[k2], u_tmp, anc_pool[0], anc_pool[1]
            )
        elif cfg.binning == "octave" and k == k1:
            u_tmp = anc_pool[-1]
            ops.append(cirq.CCX(x_msb, x_reg[k1], u_tmp))
            _emit_controlled_cuccaro_add(
                ops, u_tmp, coeff_reg[rshift : rshift + w_k], dst_reg[pos:w_dst], z, anc_pool[1:-1]
            )
            ops.append(cirq.CCX(x_msb, x_reg[k1], u_tmp))
        else:
            _emit_controlled_cuccaro_add(
                ops, x_reg[k], coeff_reg[rshift : rshift + w_k], dst_reg[pos:w_dst], z, anc_pool[1:]
            )

    for q in dst_reg:
        ops.append(cirq.X(q))


def _accum_prod_costs(
    cfg: InvSqrtConfig,
    w_coeff: int,
    coeff_frac_bits: int,
    w_dst: int,
    dst_frac_bits: int,
    u_drop: int,
    r_plain: list[int],
    r_gated: list[int],
    add_fixed_ccx: int,
    gate_fwd_ccx: int,
    min_pool: int,
    batch_len: int = 0,
    batch_specs: list[tuple[int, list[int], int]] | None = None,
) -> tuple[int, int, int]:
    """Accumulate Toffoli costs and high-part carry spans for one multiply-subtract stage."""
    f = cfg.in_frac_bits
    a = cfg.addr_bits
    shift_base = f + coeff_frac_bits - dst_frac_bits
    k1 = f - a + 1
    k2 = k1 + 1

    k_start = u_drop
    if batch_len >= 2:
        binfo = _batch_sum_width(cfg, w_coeff, coeff_frac_bits, w_dst, dst_frac_bits, u_drop, batch_len)
        assert binfo is not None
        w_s, w_ks = binfo
        min_pool = max(min_pool, w_s + 1)
        if batch_specs is not None:
            batch_specs.append((w_s, w_ks, w_dst))
        k_start += batch_len

    for k in range(k_start, cfg.u_raw_bits):
        rshift = max(0, shift_base - k)
        pos = max(0, k - shift_base)
        if rshift >= w_coeff or pos >= w_dst:
            continue
        is_gated = (cfg.binning == "octave" and k == k1) or (
            cfg.binning == "dyadic5" and k in (k1, k2)
        )
        if cfg.binning == "dyadic5" and k == k1:
            gate_fwd_ccx += 6
            min_pool = max(min_pool, 2)
        elif cfg.binning == "dyadic5" and k == k2:
            gate_fwd_ccx += 10
            min_pool = max(min_pool, 3)
        elif cfg.binning == "octave" and k == k1:
            gate_fwd_ccx += 2
            min_pool = max(min_pool, 2)

        w_k = min(w_coeff - rshift, w_dst - pos)
        nb = w_dst - pos
        r = nb - w_k
        if nb == 1:
            add_fixed_ccx += 1
        elif r == 0:
            add_fixed_ccx += 3 * w_k - 2
        elif r == 1:
            add_fixed_ccx += 3 * w_k + 1
        else:
            add_fixed_ccx += 3 * w_k + 2  # +2 for c_gate compute/uncompute
            (r_gated if is_gated else r_plain).append(r)

    return add_fixed_ccx, gate_fwd_ccx, min_pool


def _batch_fwd_ccx(w_s: int, w_ks: list[int], w_dst: int, pool_w: int) -> int | None:
    """Return exact forward CCX for one prefix batch on `anc_pool[:w_s]`, or None if infeasible."""
    rem_anc = pool_w - w_s
    if rem_anc < 1:
        return None
    build_ccx = w_ks[0]
    run_max = (1 << w_ks[0]) - 1
    for j in range(1, len(w_ks)):
        na = w_ks[j]
        run_max += (1 << na) - 1
        nb = min(w_s, max(na, run_max.bit_length()))
        r_in = nb - na
        if nb == 1:
            build_ccx += 1
        elif r_in == 0:
            build_ccx += 3 * na - 2
        elif r_in == 1:
            build_ccx += 3 * na + 1
        else:
            if rem_anc < 2:
                return None
            ci, _ = _tiled_inc_plan(r_in, rem_anc - 2)
            if ci >= 10**9:
                return None
            build_ccx += 3 * na + 2 + ci

    r_dst = w_dst - w_s
    if r_dst == 0:
        add_s_ccx = 2 * (w_s - 1)
    elif r_dst == 1:
        add_s_ccx = 2 * w_s
    else:
        ci_dst, _ = _tiled_inc_plan(r_dst, rem_anc - 1)
        if ci_dst >= 10**9:
            return None
        add_s_ccx = 2 * w_s + ci_dst
    return 2 * build_ccx + add_s_ccx


def _optimal_stage_plan(
    cfg: InvSqrtConfig, acc_bits: int, qrom_ccx_adj: int = 0
) -> tuple[int, int, int, int, int]:
    """Choose `(pool_w, s1_batch_len, s2_batch_len, tot_q, tot_ccx)` minimizing `Q * CCX`."""
    a = cfg.addr_bits
    q_fixed = (
        cfg.in_bits
        + cfg.out_bits
        + acc_bits
        + cfg.c1_bits
        + (cfg.c2_bits if cfg.degree == 2 else 0)
    )
    if cfg.binning == "dyadic5":
        qrom_ccx = max(0, 4 * (11 * (1 << (a - 4)) - 2) + qrom_ccx_adj)
    else:
        qrom_ccx = max(0, 4 * ((1 << a) - 2) + qrom_ccx_adj)

    s1_cands = [0]
    if cfg.degree == 2:
        for bl in range(2, cfg.u_raw_bits + 1):
            if _batch_sum_width(
                cfg, cfg.c2_bits, cfg.eff_c2_frac_bits, cfg.c1_bits, cfg.eff_c1_frac_bits,
                cfg.eff_u2_drop_bits, bl,
            ) is not None:
                s1_cands.append(bl)
    s2_cands = [0]
    for bl in range(2, cfg.u_raw_bits + 1):
        if _batch_sum_width(
            cfg, cfg.c1_bits, cfg.eff_c1_frac_bits, acc_bits, cfg.work_frac_bits,
            cfg.u_drop_bits, bl,
        ) is not None:
            s2_cands.append(bl)

    best_obj = 10**18
    best = (max(a - 1, 1), 0, 0, q_fixed + max(a - 1, 1), qrom_ccx)
    for s1_b in s1_cands:
        for s2_b in s2_cands:
            r_plain: list[int] = []
            r_gated: list[int] = []
            batch_specs: list[tuple[int, list[int], int]] = []
            add_fixed_ccx = 0
            gate_fwd_ccx = 0
            min_pool = max(a - 1, 1)
            if cfg.degree == 2:
                add_fixed_ccx, gate_fwd_ccx, min_pool = _accum_prod_costs(
                    cfg, cfg.c2_bits, cfg.eff_c2_frac_bits, cfg.c1_bits, cfg.eff_c1_frac_bits,
                    cfg.eff_u2_drop_bits, r_plain, r_gated, add_fixed_ccx, gate_fwd_ccx, min_pool,
                    batch_len=s1_b, batch_specs=batch_specs,
                )
            add_fixed_ccx, gate_fwd_ccx, min_pool = _accum_prod_costs(
                cfg, cfg.c1_bits, cfg.eff_c1_frac_bits, acc_bits, cfg.work_frac_bits,
                cfg.u_drop_bits, r_plain, r_gated, add_fixed_ccx, gate_fwd_ccx, min_pool,
                batch_len=s2_b, batch_specs=batch_specs,
            )
            max_need = max(
                [min_pool]
                + [max(0, r - 2) + 2 for r in r_plain]
                + [max(0, r - 2) + 3 for r in r_gated]
                + [ws + max(max(0, wd - ws - 2) + 1, 1) for ws, _, wd in batch_specs]
            )
            for pool_w in range(min_pool, max_need + 1):
                eff_plain = pool_w - 2
                eff_gated = pool_w - 3
                inc_sum = 0
                feasible = True
                for ws, wks, wd in batch_specs:
                    bc = _batch_fwd_ccx(ws, wks, wd, pool_w)
                    if bc is None:
                        feasible = False
                        break
                    inc_sum += bc
                if feasible:
                    for r in r_plain:
                        if eff_plain < 0:
                            feasible = False
                            break
                        c_r, _ = _tiled_inc_plan(r, eff_plain)
                        if c_r >= 10**9:
                            feasible = False
                            break
                        inc_sum += c_r
                if feasible:
                    for r in r_gated:
                        if eff_gated < 0:
                            feasible = False
                            break
                        c_r, _ = _tiled_inc_plan(r, eff_gated)
                        if c_r >= 10**9:
                            feasible = False
                            break
                        inc_sum += c_r
                if not feasible:
                    continue
                tot_q = q_fixed + pool_w
                tot_ccx = qrom_ccx + 2 * (gate_fwd_ccx + add_fixed_ccx + inc_sum)
                obj = tot_q * tot_ccx
                if obj < best_obj or (obj == best_obj and (tot_q, s1_b + s2_b) < (best[3], best[1] + best[2])):
                    best_obj = obj
                    best = (pool_w, s1_b, s2_b, tot_q, tot_ccx)
    return best


def _optimal_pool_width(cfg: InvSqrtConfig, acc_bits: int) -> int:
    """Choose clean ancilla pool width minimizing exact total `Q * CCX` (borrowing `anc[-1]`)."""
    return _optimal_stage_plan(cfg, acc_bits)[0]


def compile_invsqrt(
    cfg: InvSqrtConfig,
    samples_per_bin: int = 64,
    table: OctaveTable | None = None,
) -> CompiledInvSqrt:
    """Compile clean reversible 1/sqrt(x) Cirq circuit + Kickmix (.kmx) text."""
    if table is None:
        table = build_octave_table(cfg, samples_per_bin=samples_per_bin)
    f = cfg.in_frac_bits
    a = cfg.addr_bits

    # Allocate named contiguous LineQubit registers.
    cursor = 0

    def alloc(n: int) -> list[cirq.LineQubit]:
        nonlocal cursor
        qs = [cirq.LineQubit(i) for i in range(cursor, cursor + n)]
        cursor += n
        return qs

    # Shift accumulator by constant 0.5 (since 1/sqrt(x) in (0.5, 1.0] on [1, 4)):
    # drops 1 qubit unconditionally (wf vs wf+1), or 2 qubits when max(c0) < 2^wf!
    wf = cfg.work_frac_bits
    c0_offset = 1 << (wf - 1)
    if cfg.binning == "dyadic5":
        max_c0 = max(v for c0_r, _ in table.regions for v in c0_r)
    else:
        max_c0 = max(max(table.c0_lo), max(table.c0_hi))
    acc_bits = max(1, (wf - 1) if (max_c0 - c0_offset) < (1 << (wf - 1)) else wf)

    x_reg = alloc(cfg.in_bits)
    out_reg = alloc(cfg.out_bits)
    acc_reg = alloc(acc_bits)
    c1_reg = alloc(cfg.c1_bits)
    c2_reg = alloc(cfg.c2_bits) if cfg.degree == 2 else []
    # Shared clean ancilla pool: reused across QROM, carry chains, batched prefix, and gated offset MSB.
    pool_w, s1_batch, s2_batch, _, _ = _optimal_stage_plan(cfg, acc_bits)
    anc_pool = alloc(pool_w)
    qrom_targets = acc_reg + c1_reg + c2_reg
    c2_shift = acc_bits + cfg.c1_bits
    x_msb = x_reg[f + 1]
    compute_ops: list[cirq.Operation] = []

    if cfg.binning == "dyadic5":
        packed_regs = []
        for reg_i, (c0_r, c1_r) in enumerate(table.regions):
            c2_r = table.regions_c2[reg_i] if cfg.degree == 2 else (0,) * len(c0_r)
            packed_regs.append(
                [
                    (c0 - c0_offset) | (c1 << acc_bits) | (c2 << c2_shift)
                    for c0, c1, c2 in zip(c0_r, c1_r, c2_r)
                ]
            )
        x_mid = x_reg[f]
        x_frac = x_reg[f - 1]
        g0 = anc_pool[a - 2]
        g1 = anc_pool[a - 3]

        # Left octave [1, 2): [1.0, 1.5) (2^(a-2) bins) + [1.5, 2.0) (2^(a-3) bins).
        compute_ops.append(cirq.X(x_msb))
        compute_ops.append(cirq.X(x_frac))
        compute_ops.append(cirq.CCX(x_msb, x_frac, g0))
        _emit_unary_qrom(compute_ops, g0, x_reg[f - a + 1 : f - 1], anc_pool[: a - 2], qrom_targets, packed_regs[0])
        compute_ops.append(cirq.CX(x_msb, g0))
        _emit_unary_qrom(compute_ops, g0, x_reg[f - a + 2 : f - 1], anc_pool[: a - 3], qrom_targets, packed_regs[1])
        compute_ops.append(cirq.X(x_frac))
        compute_ops.append(cirq.CCX(x_msb, x_frac, g0))

        # Right octave [2, 4): [2.0, 2.5) + [2.5, 3.0) + [3.0, 4.0).
        compute_ops.append(cirq.X(x_msb))
        compute_ops.append(cirq.X(x_mid))
        compute_ops.append(cirq.CCX(x_msb, x_mid, g0))
        compute_ops.append(cirq.X(x_frac))
        compute_ops.append(cirq.CCX(g0, x_frac, g1))
        _emit_unary_qrom(compute_ops, g1, x_reg[f - a + 2 : f - 1], anc_pool[: a - 3], qrom_targets, packed_regs[2])
        compute_ops.append(cirq.CX(g0, g1))
        _emit_unary_qrom(compute_ops, g1, x_reg[f - a + 3 : f - 1], anc_pool[: a - 4], qrom_targets, packed_regs[3])
        compute_ops.append(cirq.X(x_frac))
        compute_ops.append(cirq.CCX(g0, x_frac, g1))
        compute_ops.append(cirq.CX(x_msb, g0))
        _emit_unary_qrom(compute_ops, g0, x_reg[f - a + 3 : f], anc_pool[: a - 3], qrom_targets, packed_regs[4])
        compute_ops.append(cirq.X(x_mid))
        compute_ops.append(cirq.CCX(x_msb, x_mid, g0))
    else:
        c2_lo = table.c2_lo if cfg.degree == 2 else (0,) * len(table.c0_lo)
        c2_hi = table.c2_hi if cfg.degree == 2 else (0,) * len(table.c0_hi)
        packed_lo = [
            (c0 - c0_offset) | (c1 << acc_bits) | (c2 << c2_shift)
            for c0, c1, c2 in zip(table.c0_lo, table.c1_lo, c2_lo)
        ]
        packed_hi = [
            (c0 - c0_offset) | (c1 << acc_bits) | (c2 << c2_shift)
            for c0, c1, c2 in zip(table.c0_hi, table.c1_hi, c2_hi)
        ]
        addr_lo = x_reg[f - a + 1 : f]       # length a - 1, LSB..MSB
        addr_hi = x_reg[f - a + 2 : f + 1]   # length a - 1, LSB..MSB

        # 1. Two-branch octave QROM (zero extra address multiplexing Toffolis).
        compute_ops.append(cirq.X(x_msb))
        _emit_unary_qrom(compute_ops, x_msb, addr_lo, anc_pool[: a - 1], qrom_targets, packed_lo)
        compute_ops.append(cirq.X(x_msb))
        _emit_unary_qrom(compute_ops, x_msb, addr_hi, anc_pool[: a - 1], qrom_targets, packed_hi)

    # 2. In-place Horner multiply-subtract: c1 -= c2 * u (if deg 2), then acc -= c1 * u.
    if cfg.degree == 2:
        _emit_subtract_prod_scaled(
            compute_ops,
            x_reg,
            c2_reg,
            c1_reg,
            anc_pool,
            cfg,
            coeff_frac_bits=cfg.eff_c2_frac_bits,
            dst_frac_bits=cfg.eff_c1_frac_bits,
            u_drop=cfg.eff_u2_drop_bits,
            batch_len=s1_batch,
        )
    _emit_subtract_prod_scaled(
        compute_ops,
        x_reg,
        c1_reg,
        acc_reg,
        anc_pool,
        cfg,
        coeff_frac_bits=cfg.eff_c1_frac_bits,
        dst_frac_bits=cfg.work_frac_bits,
        u_drop=cfg.u_drop_bits,
        batch_len=s2_batch,
    )

    # 3. Restore +0.5 offset while XORing rounded bits into `out` (0 Toffolis!).
    of = cfg.out_frac_bits
    g = cfg.guard_bits
    copy_ops: list[cirq.Operation] = [
        cirq.CX(acc_reg[g + i], out_reg[i]) for i in range(of - 1)
    ]
    copy_ops.append(cirq.X(out_reg[of - 1]))
    if acc_bits == wf:
        top_q = acc_reg[g + of - 1]
        copy_ops.append(cirq.CX(top_q, out_reg[of - 1]))
        copy_ops.append(cirq.CX(top_q, out_reg[of]))

    # 4. Exact reversible adjoint uncomputation (returns all ancillas to |0>).
    uncompute_ops = list(reversed(compute_ops))  # X, CX, CCX are self-inverse!

    circuit = cirq.Circuit(compute_ops + copy_ops + uncompute_ops)
    registers = {
        "x": x_reg,
        "out": out_reg,
        "anc": acc_reg + c1_reg + c2_reg + anc_pool,
    }
    kmx_text, stats = kmx.cirq_to_kmx(circuit, registers=registers)
    return CompiledInvSqrt(
        config=cfg,
        table=table,
        circuit=circuit,
        registers=registers,
        kmx_text=kmx_text,
        stats=stats,
    )


def simulate_bitsliced(
    compiled: CompiledInvSqrt,
    x_ints: np.ndarray,
    out_seed: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Vectorized 64-bit bit-sliced simulator verifying output AND strict |0> ancillas.

    Returns (out_ints, all_ancillas_clean).
    """
    n_cases = len(x_ints)
    if n_cases == 0:
        return np.empty(0, dtype=np.int64), True
    if out_seed is None:
        out_seed = np.zeros(n_cases, dtype=np.int64)

    cfg = compiled.config
    n_words = (n_cases + 63) // 64
    num_q = compiled.stats.num_qubits
    planes = np.zeros((num_q, n_words), dtype=np.uint64)

    # Pack input `x` and initial `out_seed` into bit planes.
    idx = np.arange(n_cases, dtype=np.int64)
    word_idx = idx >> 6
    bit_shifts = (idx & 63).astype(np.uint64)
    for b in range(cfg.in_bits):
        mask = ((x_ints >> b) & 1).astype(np.uint64)
        np.bitwise_or.at(planes[b], word_idx, mask << bit_shifts)
    out_off = cfg.in_bits
    for b in range(cfg.out_bits):
        mask = ((out_seed >> b) & 1).astype(np.uint64)
        np.bitwise_or.at(planes[out_off + b], word_idx, mask << bit_shifts)

    # Execute parsed .kmx ops across all 64*n_words inputs in parallel.
    for raw in compiled.kmx_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        op = parts[0]
        if op in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        if op == "X":
            q0 = int(parts[1][1:])
            planes[q0] ^= np.uint64(0xFFFFFFFFFFFFFFFF)
        elif op == "CX":
            q0 = int(parts[1][1:])
            q1 = int(parts[2][1:])
            planes[q1] ^= planes[q0]
        elif op == "CCX":
            q0 = int(parts[1][1:])
            q1 = int(parts[2][1:])
            q2 = int(parts[3][1:])
            planes[q2] ^= planes[q0] & planes[q1]
        else:
            raise ValueError(f"Unexpected op in bit-sliced sim: {line}")

    # Mask off unused tail bits in the last 64-bit word.
    rem = n_cases & 63
    valid_last = np.uint64((1 << rem) - 1) if rem else np.uint64(0xFFFFFFFFFFFFFFFF)
    planes[:, -1] &= valid_last

    # Verify input register `x` preserved verbatim and every ancilla returned to |0>.
    anc_off = cfg.in_bits + cfg.out_bits
    anc_clean = bool(np.all(planes[anc_off:] == 0))
    for b in range(cfg.in_bits):
        got_b = ((planes[b, word_idx] >> bit_shifts) & np.uint64(1)).astype(np.int64)
        if not np.array_equal(got_b, (x_ints >> b) & 1):
            anc_clean = False
            break

    out_ints = np.zeros(n_cases, dtype=np.int64)
    for b in range(cfg.out_bits):
        got_b = ((planes[out_off + b, word_idx] >> bit_shifts) & np.uint64(1)).astype(np.int64)
        out_ints |= got_b << b
    return out_ints, anc_clean


def _estimate_invsqrt_cost_lb(cfg: InvSqrtConfig) -> int:
    """Fast O(1) analytic lower bound on `Q * CCX` (exact up to <= 16 zero-subtree QROM CCXs)."""
    acc_lb = max(1, cfg.work_frac_bits - 1)
    _, _, _, q_lb, ccx_lb = _optimal_stage_plan(cfg, acc_lb, qrom_ccx_adj=-16)
    return q_lb * ccx_lb


def _region_heads_ok(cfg: InvSqrtConfig, target_err: float, spb: int) -> bool:
    """Fast worst-case boundary-bin screen (leftmost bin of each region) before full table fit."""
    f, a = cfg.in_frac_bits, cfg.addr_bits
    if cfg.binning == "dyadic5":
        bins = [(lo, w) for lo, _, w in _dyadic5_specs(f, a)]
    else:
        bins = [(1 << f, 1 << (f - a + 1)), (1 << (f + 1), 1 << (f - a + 2))]
    for lo_int, w_int in bins:
        _, _, _, err = _fit_bin(lo_int, w_int, cfg, spb, target_err)
        if err > target_err:
            return False
    return True


def optimize_invsqrt_config(
    in_frac_bits: int,
    out_frac_bits: int,
    target_err: float,
    addr_range: Sequence[int] | None = None,
    guard_range: Sequence[int] | None = None,
    samples_per_bin: int = 64,
    tighten_c1: bool = True,
    binnings: Sequence[str] = ("octave", "dyadic5"),
    degrees: Sequence[int] = (1,),
) -> CompiledInvSqrt:
    """Search `(degree, binning, addr_bits, guard_bits, c1, c2, u_drop, u2_drop)` minimizing Q * CCX."""
    if addr_range is None:
        addr_range = range(2, min(in_frac_bits + 1, 10))
    if guard_range is None:
        guard_range = (
            (1, 2, 3)
            if out_frac_bits <= 16
            else ((2, 3, 4, 5) if out_frac_bits <= 22 else (3, 4, 5, 6))
        )

    cands: list[tuple[int, InvSqrtConfig]] = []
    for degree in degrees:
        for binning in binnings:
            min_a = 4 if binning == "dyadic5" else 2
            extra_u = 3 if binning == "dyadic5" else 2
            for a in addr_range:
                if a < min_a or a > in_frac_bits + 1:
                    continue
                # Continuous Chebyshev lower bound on leftmost bin [1, 1 + 2^(1-a)): skip infeasible `a` early.
                h0 = 2.0 ** (1 - a)
                if degree == 1:
                    err_cont = 0.75 * ((1.0 + h0) ** -2.5) * (h0 ** 2) / 16.0
                else:
                    err_cont = 1.875 * ((1.0 + h0) ** -3.5) * (h0 ** 3) / 192.0
                if err_cont > target_err:
                    continue
                raw_u = in_frac_bits - a + extra_u
                for g in guard_range:
                    def_c1 = max(4, (out_frac_bits + g) - (a - 2) + 1)
                    c1_cands = (
                        range(max(4, def_c1 - 3), def_c1 + 2)
                        if tighten_c1
                        else (def_c1,)
                    )
                    # Analytic error filter on u1 LSB drop: ~0.5 * (2^u1 - 1) * 2^-f <= 2.0 * target_err.
                    u1_cands = [
                        u1 for u1 in range(0, max(1, raw_u - 1))
                        if u1 == 0 or (0.5 * ((1 << u1) - 1) * (2.0 ** -in_frac_bits)) <= 2.0 * target_err
                    ] or [0]
                    for c1_f in c1_cands:
                        def_c2 = max(3, c1_f - (a - 2))
                        c2_cands: Sequence[int | None] = (
                            range(max(3, def_c2 - 4), def_c2 + 1) if (degree == 2 and tighten_c1)
                            else ((def_c2,) if degree == 2 else (None,))
                        )
                        u2_cands: Sequence[int | None] = (
                            [
                                u2 for u2 in range(0, max(1, raw_u - 1))
                                if u2 == 0 or (0.375 * (2.0 ** (u2 - in_frac_bits - a + 2))) <= 2.0 * target_err
                            ] or [0]
                            if (degree == 2 and tighten_c1)
                            else (None,)
                        )
                        for c2_f in c2_cands:
                            for u_drop in u1_cands:
                                for u2_drop in u2_cands:
                                    cfg = InvSqrtConfig(
                                        in_frac_bits=in_frac_bits,
                                        out_frac_bits=out_frac_bits,
                                        addr_bits=a,
                                        guard_bits=g,
                                        c1_frac_bits=c1_f,
                                        u_drop_bits=u_drop,
                                        binning=binning,
                                        degree=degree,
                                        c2_frac_bits=c2_f,
                                        u2_drop_bits=u2_drop,
                                    )
                                    cands.append((_estimate_invsqrt_cost_lb(cfg), cfg))

    # Branch-and-bound in ascending analytic cost order with 2-stage (fast spb=16 + full spb) screen.
    cands.sort(key=lambda item: item[0])
    best: CompiledInvSqrt | None = None
    verify_spb = max(samples_per_bin, 256) if 2 in degrees else samples_per_bin
    screen_spb = min(16, verify_spb)
    dense_spb = max(verify_spb, 2048) if 2 in degrees and out_frac_bits >= 12 else verify_spb
    for lb, cfg in cands:
        if best is not None and lb > best.vqcc_cost * 1.02:
            break
        if screen_spb < verify_spb and not _region_heads_ok(cfg, target_err * 1.05, screen_spb):
            continue
        if not _region_heads_ok(cfg, target_err, verify_spb):
            continue
        tbl = build_octave_table(cfg, samples_per_bin=verify_spb, max_allowed_err=target_err)
        if tbl.max_abs_err_sampled > target_err:
            continue
        if dense_spb > verify_spb:
            tbl = build_octave_table(cfg, samples_per_bin=dense_spb, max_allowed_err=target_err)
            if tbl.max_abs_err_sampled > target_err:
                continue
        max_bin_w = 1 << (in_frac_bits - cfg.addr_bits + (3 if cfg.binning == "dyadic5" else 2))
        ex_spb = max(dense_spb, max_bin_w) if max_bin_w <= 65536 else dense_spb
        if ex_spb > dense_spb:
            tbl = build_octave_table(cfg, samples_per_bin=ex_spb, max_allowed_err=target_err)
            if tbl.max_abs_err_sampled > target_err:
                continue
        comp = compile_invsqrt(cfg, samples_per_bin=ex_spb, table=tbl)
        if best is None or comp.vqcc_cost < best.vqcc_cost:
            best = comp
    if best is None:
        raise RuntimeError(
            f"No invsqrt config met target_err={target_err:.3e} "
            f"for (in_f={in_frac_bits}, out_f={out_frac_bits})"
        )
    return best
