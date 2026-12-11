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

"""Full end-to-end Reed-Solomon DQI decoder benchmark over GF(2^m).

Models and verifies ALL 4 pipeline stages:
  1. Syndrome generation: S_j = r(alpha^(j+1)), j=0..2t-1
     -> Pure linear map over GF(2) (CNOT-only = 0 Toffolis!).
  2. Key equation solver: sigma(x) via EEA / BM / bm_cached / iBM (Karatsuba + tower backend).
  3. Chien search: evaluate sigma(alpha^-i) for i=0..n-1
     -> Constant evaluations are pure CNOT (0 Toffolis!); m-bit zero-test NOR costs (m-1) Toffolis/pos.
  4. Forney error-magnitude evaluation: e_i = Omega(alpha^-i) / sigma'(alpha^-i)
     -> Omega(x) = S(x) * sigma(x) mod x^(2t) (t*(t+1) GF muls worst-case, deg Omega < t).
     -> In char 2, formal derivative sigma'(x) = sum_{odd j} sigma_j x^(j-1) (free!).
     -> Compares TWO reversible Forney architectures:
        * naive_n_slot: evaluates Omega/sigma' at all n positions (n inversions + n muls!)
        * packed_t_slot: routes the <= t hit positions (via compact MUX / Benes-style pack)
          so only t inversions + t muls are paid (huge savings when t << n!).

Every random multi-error codeword trial verifies 100% exact recovery of BOTH error positions
AND exact non-zero error magnitudes e_i in GF(2^m), reconstructing the original codeword!
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import random

import gf2_circuits as gf2c
import rs_decoder_cost as rs


def compute_omega(gf: rs.GF2m, synd: list[int], sigma: list[int], t: int) -> list[int]:
    """Error evaluator polynomial Omega(x) = S(x) * sigma(x) mod x^(2t) (deg < t for valid errors)."""
    out = [0] * t
    for i in range(min(len(sigma), t + 1)):
        si = sigma[i]
        if si == 0:
            continue
        for j in range(t - i):
            out[i + j] ^= gf.mul(si, synd[j])
    return rs.trim_poly(out)


def formal_derivative_char2(poly: list[int]) -> list[int]:
    """Formal derivative in GF(2^m)[x]: even-degree terms vanish, odd j -> x^(j-1)."""
    if len(poly) <= 1:
        return [0]
    out = [0] * (len(poly) - 1)
    for j in range(1, len(poly), 2):
        out[j - 1] = poly[j]
    return rs.trim_poly(out)


def forney_error_values(
    gf: rs.GF2m,
    synd: list[int],
    sigma: list[int],
    locs: list[int],
    t: int,
) -> dict[int, int]:
    """Recover exact error magnitude e_i for each narrow-sense RS error location i (fcr=1).

    For narrow-sense RS (S_j = sum e_k alpha^(k*(j+1)), j=0..2t-1):
      e_i = Omega(X_i^-1) / sigma'(X_i^-1), where X_i = alpha^i.
    """
    omega = compute_omega(gf, synd, sigma, t)
    sigma_prime = formal_derivative_char2(sigma)
    errs: dict[int, int] = {}
    alpha = 2
    for pos in locs:
        x_inv = gf.pow(alpha, (gf.size - 1) - pos) if pos > 0 else 1
        num = gf.poly_eval(omega, x_inv)
        den = gf.poly_eval(sigma_prime, x_inv)
        # Note: in characteristic 2, minus sign vanishes.
        errs[pos] = gf.mul(num, gf.inv(den))
    return errs


def decode_rs_full(
    gf: rs.GF2m, received: list[int], t: int, solver: str = "bm_cached"
) -> list[int]:
    """End-to-end RS correction: returns corrected codeword."""
    n = len(received)
    synd = rs.rs_syndromes(gf, received, 2 * t)
    if not any(synd):
        return list(received)
    fn = {
        "eea": rs.key_eq_eea,
        "bm": rs.key_eq_bm,
        "bm_cached": rs.key_eq_bm_cached,
        "ibm": rs.key_eq_ibm,
    }[solver]
    sigma = fn(gf, synd, t)
    locs = rs.chien_roots(gf, sigma, n)
    errs = forney_error_values(gf, synd, sigma, locs, t)
    corrected = list(received)
    for pos, mag in errs.items():
        corrected[pos] ^= mag
    return corrected


def rs_generator_poly(gf: rs.GF2m, two_t: int) -> list[int]:
    """Narrow-sense generator polynomial g(x) = prod_{j=1}^{2t} (x - alpha^j)."""
    g = [1]
    alpha = 2
    for j in range(1, two_t + 1):
        root = gf.pow(alpha, j)
        g = rs.poly_mul(gf, g, [root, 1])
    return g


def rs_encode(gf: rs.GF2m, msg: list[int], two_t: int, gen: list[int]) -> list[int]:
    """Non-systematic exact RS codeword c(x) = msg(x) * g(x) padded to length n = 2^m - 1."""
    n = gf.size - 1
    cw = rs.poly_mul(gf, msg, gen)
    if len(cw) > n:
        raise ValueError(f"Message too long for RS({n}, {n - two_t})")
    return cw + [0] * (n - len(cw))


@dataclass(frozen=True)
class FullPipelineStats:
    m: int
    n: int
    t: int
    solver: str
    backend: str
    forney_mode: str
    trials: int
    exact_codeword_rate: float
    synd_toff: int
    keyeq_toff: int
    chien_toff: int
    forney_toff: int
    total_toff: int
    peak_qubits: int
    tq_product: int


def benchmark_full_pipeline(
    m: int,
    t: int,
    solver: str = "bm_cached",
    backend: str = "karatsuba_tower",
    forney_mode: str = "packed_t",
    schedule: str = "coherent_static",
    trials: int = 40,
    seed: int = 2026,
) -> FullPipelineStats:
    gf = rs.GF2m(m)
    n = gf.size - 1
    k_msg = n - 2 * t
    gen = rs_generator_poly(gf, 2 * t)
    rng = random.Random(seed)

    ok = 0
    for _ in range(trials):
        msg = [rng.randint(0, gf.size - 1) for _ in range(k_msg)]
        cw = rs_encode(gf, msg, 2 * t, gen)
        rx = list(cw)
        n_err = rng.randint(0, t)
        for p in rng.sample(range(n), n_err):
            rx[p] ^= rng.randint(1, gf.size - 1)
        if decode_rs_full(gf, rx, t, solver=solver) == cw:
            ok += 1

    # Stage 1: Syndromes S_j = sum_i r_i * alpha^(i*(j+1)) -> pure GF(2) linear map (0 Toffolis).
    synd_toff = 0

    # Stage 2: Key equation solver.
    key_st = rs.benchmark_solver(
        solver, m, t, trials=min(trials, 25), seed=seed, backend=backend, schedule=schedule
    )
    keyeq_toff = key_st.toffoli_est

    mul_toff, inv_toff, inv_scratch_q = rs.backend_op_costs(m, backend)

    # Stage 3: Chien search — constant poly eval is pure CNOT (0 Toffolis);
    # Gate-level cirq_gf2_tower uses exact n*(2m-3) CCX (top CCX writes hit_i directly without repeat!).
    if backend in ("cirq_anf_fwd", "cirq_eager_clean"):
        chien_toff = n * (2 * m - 3)
    else:
        chien_toff = 2 * n * (m - 1)

    # Stage 4: Forney — Omega(x) = S(x) * sigma(x) mod x^t uses t*(t+1)/2 GF muls (+ uncompute).
    omega_muls = t * (t + 1) // 2
    omega_toff = 2 * omega_muls * mul_toff
    if forney_mode == "naive_n":
        # Invert sigma'(alpha^-i) and multiply by Omega(alpha^-i) at all n positions (controlled on hit_i).
        eval_toff = 2 * n * (inv_toff + mul_toff + m)
        forney_extra_q = (t + 2) * m + inv_scratch_q + n  # Omega + scratch + n hit flags
    elif forney_mode == "packed_t":
        # Compact the <= t flagged (Omega_i, sigma'_i) pairs into t slots while streaming i=0..n-1:
        # Increment small counter + controlled write into t slots of width 2m + pos_bits.
        pos_bits = math.ceil(math.log2(n + 1))
        slot_bits = 2 * m + pos_bits
        # Streaming unary counter compare (ceil(log2(t+1))) + t controlled XOR writes per position
        # amortized via shift-chain insertion (n * t * (1 + ...) -> simple controlled swap chain):
        # Exact simple coherent packer: for each i in 0..n-1, 1 counter eq check per slot + c-write.
        pack_toff = 2 * n * (t * (pos_bits + 2 * m) // 4 + m)
        # Better: only invert & multiply the t packed slots!
        eval_toff = pack_toff + 2 * t * (inv_toff + mul_toff)
        forney_extra_q = (t + 1) * m + t * slot_bits + inv_scratch_q
    elif forney_mode == "packed_pos_tree":
        # Pack ONLY the m-bit hit roots X_i^-1 = alpha^-i (3x narrower than (Omega_i, sigma'_i, pos_i)!)
        # via prefix-sum butterfly compaction, then evaluate Omega(X_i^-1) & sigma'(X_i^-1) on ONLY
        # the t packed roots using Horner's method (~ (t-1) + (t//2) GF muls per root).
        log_t = math.ceil(math.log2(max(2, t)))
        # Streaming chunked merge compaction over m-bit words (plus 1 valid flag bit).
        pack_toff = 2 * n * (log_t * (m + 1) + log_t)
        horner_muls_per_root = max(0, t - 1) + max(0, (t + 1) // 2 - 1)
        eval_toff = pack_toff + 2 * t * (horner_muls_per_root * mul_toff + inv_toff + mul_toff)
        forney_extra_q = (t + 1) * m + t * (m + 1) + inv_scratch_q + m * log_t
    else:
        raise ValueError(f"Unknown forney_mode: {forney_mode}")
    forney_toff = omega_toff + eval_toff

    # Peak qubits: input received word (n*m) is held throughout DQI state; stages 2..4 reuse workspace.
    word_qubits = n * m
    stage_ws = max(key_st.peak_qubits_est, 2 * t * m + forney_extra_q)
    peak_qubits = word_qubits + stage_ws
    total_toff = synd_toff + keyeq_toff + chien_toff + forney_toff
    return FullPipelineStats(
        m=m,
        n=n,
        t=t,
        solver=solver,
        backend=backend,
        forney_mode=forney_mode,
        trials=trials,
        exact_codeword_rate=ok / trials,
        synd_toff=synd_toff,
        keyeq_toff=keyeq_toff,
        chien_toff=chien_toff,
        forney_toff=forney_toff,
        total_toff=total_toff,
        peak_qubits=peak_qubits,
        tq_product=total_toff * peak_qubits,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    rows: list[FullPipelineStats] = []
    for m, t in ((6, 4), (6, 8), (8, 4), (8, 8), (8, 12)):
        for backend, solver, fmode in (
            ("schoolbook", "eea", "naive_n"),
            ("karatsuba_tower", "bm_cached", "naive_n"),
            ("karatsuba_tower", "bm_cached", "packed_t"),
            ("karatsuba_tower", "bm_cached", "packed_pos_tree"),
            ("karatsuba_tower", "ibm", "packed_pos_tree"),
        ):
            rows.append(
                benchmark_full_pipeline(
                    m=m,
                    t=t,
                    solver=solver,
                    backend=backend,
                    forney_mode=fmode,
                    schedule="coherent_static",
                    trials=args.trials,
                )
            )
    if args.as_json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
        return 0
    print(
        f"{'RS(n,k)':<10} {'t':>2} {'Config':<22} {'Pass':>6} {'KeyEq':>8} {'Chien':>6} "
        f"{'Forney':>8} {'TotToff':>9} {'PeakQ':>6} {'T*Q*':>13}"
    )
    print("-" * 101)
    for r in rows:
        cfg = f"{r.backend[:2]}/{r.solver[:4]}/{r.forney_mode}"
        print(
            f"({r.n},{r.n-2*r.t:<3}) {r.t:>2} {cfg:<22} {r.exact_codeword_rate*100:>5.1f}% "
            f"{r.keyeq_toff:>8} {r.chien_toff:>6} {r.forney_toff:>8} "
            f"{r.total_toff:>9} {r.peak_qubits:>6} {r.tq_product:>13}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
