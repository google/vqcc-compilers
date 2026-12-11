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

"""Clean-room Kaggle VQCC 3-benchmark local scorer and elasticity analyzer.

Scores an archive produced by `package_submission.build_submission_zip` (or direct
`BenchmarkMetrics`) using the published geometric-mean formula:

    Score = ( (cost_ref_inv / cost_inv)
            * (cost_ref_dqi / cost_dqi)
            * (cost_ref_dft / cost_dft) ) ** (1 / 3)

with exact `.kmx` gate counting inside the `.zip` archive:
  - `invsqrt`:  Q * (Toffoli + T / 4)
  - `dqi`:      R(eps_upper) * Q^2 * T   (or T * Q^2 / R(eps) if `invert_dqi_r=True`!)
                where R(eps) = ln(2) - ln(0.5 + 2 * eps) for 0 <= eps < 0.25.
  - `dfthcsos`: lambda_eff * T * Q,      lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))

Default reference costs are placeholders clearly marked as provisional until replaced
by the official Kaggle evaluation script constants via `ReferenceCosts(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import zipfile

import kickmix_bridge as kmx
import package_submission as pkg

_ANGLE_KMX_RE = re.compile(r"^dfthcsos/angle_k_(\d+)\.kmx$")


@dataclass(frozen=True)
class ReferenceCosts:
    """Reference baseline costs `(cost_ref)` for the 3 VQCC benchmarks."""

    invsqrt: float
    dqi: float
    dfthcsos: float
    source: str = "provisional"
    invert_dqi_r: bool = False  # Lock polarity against official evaluator once downloaded!

    def __post_init__(self) -> None:
        if self.invsqrt <= 0 or self.dqi <= 0 or self.dfthcsos <= 0:
            raise ValueError("All reference costs must be strictly positive")


@dataclass(frozen=True)
class KmxCounts:
    """Exact parsed logical qubit width and gate counts for a `.kmx` text."""

    num_qubits: int
    toffolis: int  # CCX + CCZ + CSWAP
    t_gates: int   # T + T_DAG
    cx_gates: int
    x_gates: int
    num_ops: int

    @property
    def toffoli_equiv(self) -> float:
        return float(self.toffolis) + 0.25 * float(self.t_gates)


@dataclass(frozen=True)
class ScoreBreakdown:
    """Detailed per-benchmark costs, ratios, geometric mean, and log-score sensitivities."""

    invsqrt_cost: float
    dqi_cost: float
    dfthcsos_cost: float
    invsqrt_ratio: float
    dqi_ratio: float
    dfthcsos_ratio: float
    geometric_mean: float
    log_score: float
    reference_source: str
    invert_dqi_r: bool
    max_angle_qubits: int
    n_angle_circuits: int
    elasticities: dict[str, float]  # d(ln Score) / d(ln param): negative means smaller=better


def parse_kmx_counts(kmx_text: str) -> KmxCounts:
    """Parse exact qubit width and non-Clifford/Clifford counts from `.kmx` text."""
    qubits: set[int] = set()
    toff = 0
    t_cnt = 0
    cx_cnt = 0
    x_cnt = 0
    ops = 0

    for raw in kmx_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        op = parts[0]
        if op == "REGISTER":
            continue
        if op == "APPEND_TO_REGISTER":
            qubits.add(int(parts[1][1:]))
            continue
        ops += 1
        for tok in parts[1:]:
            if tok.startswith("q") and tok[1:].isdigit():
                qubits.add(int(tok[1:]))
        if op in ("CCX", "CCZ", "CSWAP"):
            toff += 1
        elif op in ("T", "T_DAG"):
            t_cnt += 1
        elif op == "CX":
            cx_cnt += 1
        elif op == "X":
            x_cnt += 1
        elif op in ("Z", "CZ", "S", "SWAP", "R"):
            pass
        else:
            raise ValueError(f"Unsupported .kmx op: {line}")

    return KmxCounts(
        num_qubits=len(qubits),
        toffolis=toff,
        t_gates=t_cnt,
        cx_gates=cx_cnt,
        x_gates=x_cnt,
        num_ops=ops,
    )


def compute_elasticities(e_gap: float, lam: float, eps_upper: float, invert_dqi_r: bool) -> dict[str, float]:
    """Exact analytic elasticities `d(ln Score) / d(ln x)` (a 1% cut in x gains `-e`% Score).

    Notice `dqi_Q` has magnitude `2/3` (`2x` stronger than `dqi_T`, `invsqrt_Q`, `invsqrt_T`,
    `dfthcsos_Q`, and `dfthcsos_T`, which each have magnitude `1/3`!).
    """
    denom = 2.0 * lam - e_gap
    if denom <= 0.0:
        raise ValueError(f"Require 2*lam > e_gap, got lam={lam}, e_gap={e_gap}")
    # lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))
    d_ln_leff_d_ln_lam = lam / denom
    d_ln_leff_d_ln_egap = (lam - e_gap) / denom

    r_val = kmx.dqi_r_penalty(eps_upper)
    # d(ln R)/d(ln eps) = (-2 * eps) / ((0.5 + 2*eps) * R)
    d_ln_r_d_ln_eps = (-2.0 * eps_upper) / ((0.5 + 2.0 * eps_upper) * r_val) if eps_upper > 0 else 0.0
    r_sign = 1.0 if invert_dqi_r else -1.0

    return {
        "invsqrt_Q": -1.0 / 3.0,
        "invsqrt_T": -1.0 / 3.0,
        "dqi_Q": -2.0 / 3.0,
        "dqi_T": -1.0 / 3.0,
        "dqi_eps": (r_sign / 3.0) * d_ln_r_d_ln_eps,
        "dfthcsos_Q": -1.0 / 3.0,
        "dfthcsos_T": -1.0 / 3.0,
        "dfthcsos_Lambda": -(1.0 / 3.0) * d_ln_leff_d_ln_lam,
        "dfthcsos_E_gap": -(1.0 / 3.0) * d_ln_leff_d_ln_egap,
    }


def score_metrics(
    inv_q: int,
    inv_toff: int,
    dqi_q: int,
    dqi_toff: int,
    dqi_eps_upper: float,
    dft_q: int,
    dft_toff: int,
    dft_e_gap: float,
    dft_lambda: float,
    refs: ReferenceCosts,
    inv_t: int = 0,
    max_angle_qubits: int = 0,
    n_angle_circuits: int = 0,
) -> ScoreBreakdown:
    """Compute exact 3-benchmark geometric-mean score from numeric metrics."""
    c_inv = kmx.invsqrt_cost(inv_q, inv_toff, inv_t)
    c_dqi = kmx.dqi_cost(dqi_q, dqi_toff, dqi_eps_upper, invert_r=refs.invert_dqi_r)
    c_dft = kmx.dfthcsos_cost(dft_e_gap, dft_lambda, dft_toff, dft_q)
    if c_inv <= 0 or c_dqi <= 0 or c_dft <= 0:
        raise ValueError(f"Non-positive benchmark cost: inv={c_inv}, dqi={c_dqi}, dft={c_dft}")

    r_inv = refs.invsqrt / c_inv
    r_dqi = refs.dqi / c_dqi
    r_dft = refs.dfthcsos / c_dft
    gm = kmx.geometric_mean_score((r_inv, r_dqi, r_dft))
    elast = compute_elasticities(dft_e_gap, dft_lambda, dqi_eps_upper, refs.invert_dqi_r)
    return ScoreBreakdown(
        invsqrt_cost=c_inv,
        dqi_cost=c_dqi,
        dfthcsos_cost=c_dft,
        invsqrt_ratio=r_inv,
        dqi_ratio=r_dqi,
        dfthcsos_ratio=r_dft,
        geometric_mean=gm,
        log_score=math.log(gm),
        reference_source=refs.source,
        invert_dqi_r=refs.invert_dqi_r,
        max_angle_qubits=max_angle_qubits,
        n_angle_circuits=n_angle_circuits,
        elasticities=elast,
    )


def score_submission_zip(
    zip_path: str | Path,
    refs: ReferenceCosts,
    dqi_eps_upper: float,
    dft_e_gap: float,
    dft_lambda: float,
) -> ScoreBreakdown:
    """Validate a `.kmx`-based submission `.zip` and score its parsed circuit costs."""
    val = pkg.validate_submission_zip(zip_path)
    if not val["ok"]:
        raise ValueError(f"Invalid submission zip: {val['errors']}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        if "invsqrt.kmx" not in names or "dqi.kmx" not in names:
            raise ValueError("score_submission_zip requires text .kmx files (invsqrt.kmx, dqi.kmx)")
        inv_c = parse_kmx_counts(zf.read("invsqrt.kmx").decode("utf-8"))
        dqi_c = parse_kmx_counts(zf.read("dqi.kmx").decode("utf-8"))

        angle_files = sorted(
            (int(m.group(1)), name)
            for name in names
            if (m := _ANGLE_KMX_RE.match(name))
        )
        if not angle_files:
            raise ValueError("No text dfthcsos/angle_k_<i>.kmx circuits found")
        dft_toff = 0
        dft_max_q = 0
        for _, af in angle_files:
            ac = parse_kmx_counts(zf.read(af).decode("utf-8"))
            dft_toff += ac.toffolis
            dft_max_q = max(dft_max_q, ac.num_qubits)

    return score_metrics(
        inv_q=inv_c.num_qubits,
        inv_toff=inv_c.toffolis,
        inv_t=inv_c.t_gates,
        dqi_q=dqi_c.num_qubits,
        dqi_toff=dqi_c.toffolis,
        dqi_eps_upper=dqi_eps_upper,
        dft_q=dft_max_q,
        dft_toff=max(1, dft_toff),
        dft_e_gap=dft_e_gap,
        dft_lambda=dft_lambda,
        refs=refs,
        max_angle_qubits=dft_max_q,
        n_angle_circuits=len(angle_files),
    )


def delta_log_score(before: ScoreBreakdown, after: ScoreBreakdown) -> float:
    """Return `ln(Score_after / Score_before)`; positive means improvement."""
    return after.log_score - before.log_score
