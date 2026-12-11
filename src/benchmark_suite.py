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

"""Clean-room end-to-end 3-benchmark VQCC submission builder & scoring harness.

Wires all three reversible compilers into valid submission `.zip` archives and
end-to-end official-scale scorecards:
  1. `invsqrt`: `invsqrt_compiler.compile_invsqrt` (`degree=1` or `2`, `dyadic5` or `octave`).
  2. `dqi`: `dqi_compiler.compile_dqi_decoder` / `exact_dqi_decoder_stats` (`reuse_bm_anc`).
  3. `dfthcsos`: `dfthcsos_factorizer.factorize_from_leaves` + `export_dfthcsos_bundle` (<= 128Q).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

import dfthcsos_factorizer as dff
import dqi_compiler as dc
import invsqrt_compiler as isc
import kickmix_bridge as kmx
import local_score as ls
import package_submission as pkg


@dataclass(frozen=True)
class DryRunResult:
    """Validated `.zip` submission artifact summary and local score breakdown."""

    zip_path: str
    validation: dict
    score: ls.ScoreBreakdown
    invsqrt_qubits: int
    invsqrt_ccx: int
    dqi_qubits: int
    dqi_ccx: int
    dfthcsos_max_qubits: int
    dfthcsos_tot_ccx: int
    dfthcsos_lambda_shifted: float
    dfthcsos_lambda_eff: float


def localized_chemistry_leaves(
    m_orbitals: int,
    n_leaves: int,
    xi: float = 2.0,
    seed: int = 42,
    diag_gap: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic localized symmetric 1-body/2-body leaves for dry-run benchmarking."""
    rng = np.random.default_rng(seed + m_orbitals * 10 + n_leaves)
    h1 = np.zeros((m_orbitals, m_orbitals), dtype=np.float64)
    for i in range(m_orbitals):
        h1[i, i] = -1.2 - 0.05 * i
        if i + 1 < m_orbitals:
            h1[i, i + 1] = h1[i + 1, i] = -0.35

    signs = np.ones(n_leaves, dtype=np.float64)
    idx = np.arange(m_orbitals, dtype=np.float64)
    dist = np.abs(idx[:, None] - idx[None, :])
    decay = np.exp(-dist / xi)
    orb_gap = np.diag(np.linspace(0.2, 0.2 + diag_gap, m_orbitals)) if diag_gap > 0.0 else 0.0
    l_mats = np.zeros((n_leaves, m_orbitals, m_orbitals), dtype=np.float64)
    for l_idx in range(n_leaves):
        raw = rng.normal(0.0, 0.45 / max(1.0, np.sqrt(n_leaves)), size=(m_orbitals, m_orbitals))
        sym = 0.5 * (raw + raw.T) * decay
        if diag_gap > 0.0:
            sym = sym / (1.0 + 0.2 * l_idx) + orb_gap / (1.0 + 0.3 * l_idx)
        l_mats[l_idx] = sym
    return h1, signs, l_mats


def build_vqcc_submission(
    work_dir: str | Path,
    out_zip: str | Path,
    invsqrt_cfg: isc.InvSqrtConfig,
    dqi_m: int = 4,
    dqi_t: int = 2,
    dqi_packed: bool = True,
    dqi_reuse_bm_anc: bool = True,
    dft_orbitals: int = 8,
    dft_n_elec: int = 4,
    dft_leaves: int = 4,
    dft_angle_bits: int = 14,
    dft_prune_tol: float = 1e-4,
    dft_e_gap: float = 1.0,
    dqi_eps_upper: float = 0.05,
    refs: ls.ReferenceCosts | None = None,
    invsqrt_samples_per_bin: int = 128,
) -> DryRunResult:
    """Compile all 3 VQCC benchmarks into `.kmx`/`.npz`, package atomically, and score."""
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)

    inv_comp = isc.compile_invsqrt(invsqrt_cfg, samples_per_bin=invsqrt_samples_per_bin)
    inv_path = wd / "invsqrt.kmx"
    inv_path.write_text(inv_comp.kmx_text, encoding="utf-8")

    dqi_comp = dc.compile_dqi_decoder(
        m=dqi_m,
        t=dqi_t,
        emit_kmx=True,
        packed=dqi_packed,
        reuse_bm_anc=dqi_reuse_bm_anc,
    )
    assert dqi_comp.kmx_text is not None
    dqi_path = wd / "dqi.kmx"
    dqi_path.write_text(dqi_comp.kmx_text, encoding="utf-8")

    h1, signs, l_mats = localized_chemistry_leaves(dft_orbitals, dft_leaves, seed=17)
    fact = dff.factorize_from_leaves(h1, signs, l_mats, n_elec=dft_n_elec, apply_shift=True)
    bundle = dff.export_dfthcsos_bundle(
        wd / "dfthcsos",
        fact,
        angle_bits=dft_angle_bits,
        use_rcm=True,
        prune_tol=dft_prune_tol,
        e_gap_ha=dft_e_gap,
    )

    zip_report = pkg.build_submission_zip(
        out_zip,
        invsqrt_path=inv_path,
        dqi_path=dqi_path,
        angle_paths=bundle["angle_paths"],
        npz_path=bundle["npz_path"],
    )

    if refs is None:
        # Provisional unit-ratio reference anchored to current dry-run baseline.
        c_inv = kmx.invsqrt_cost(inv_comp.stats.num_qubits, inv_comp.stats.ccx_count, inv_comp.stats.t_count)
        c_dqi = kmx.dqi_cost(dqi_comp.stats.num_qubits, dqi_comp.stats.ccx_count, dqi_eps_upper)
        c_dft = kmx.dfthcsos_cost(dft_e_gap, bundle["lambda_shifted"], bundle["total_angle_ccx"], bundle["max_angle_qubits"])
        refs = ls.ReferenceCosts(invsqrt=c_inv, dqi=c_dqi, dfthcsos=c_dft, source="self_baseline")

    score = ls.score_submission_zip(
        out_zip,
        refs=refs,
        dqi_eps_upper=dqi_eps_upper,
        dft_e_gap=dft_e_gap,
        dft_lambda=bundle["lambda_shifted"],
    )
    return DryRunResult(
        zip_path=str(out_zip),
        validation=zip_report,
        score=score,
        invsqrt_qubits=inv_comp.stats.num_qubits,
        invsqrt_ccx=inv_comp.stats.ccx_count,
        dqi_qubits=dqi_comp.stats.num_qubits,
        dqi_ccx=dqi_comp.stats.ccx_count,
        dfthcsos_max_qubits=bundle["max_angle_qubits"],
        dfthcsos_tot_ccx=bundle["total_angle_ccx"],
        dfthcsos_lambda_shifted=bundle["lambda_shifted"],
        dfthcsos_lambda_eff=bundle["lambda_eff"],
    )


def run_official_scale_report(
    dqi_eps_upper: float = 0.05,
    dft_e_gap: float = 1.6,
    invert_dqi_r: bool = False,
) -> dict:
    """Compute gate-exact full-scale frontier across all 3 official VQCC regimes."""
    inv16 = isc.compile_invsqrt(
        isc.InvSqrtConfig(
            16, 16, 7, 3, c1_frac_bits=12, c2_frac_bits=5,
            u_drop_bits=1, u2_drop_bits=6, binning="octave", degree=2,
        ),
        samples_per_bin=2048,
    )
    inv20 = isc.compile_invsqrt(
        isc.InvSqrtConfig(
            20, 20, 7, 4, c1_frac_bits=17, c2_frac_bits=8,
            u_drop_bits=0, u2_drop_bits=7, binning="octave", degree=2,
        ),
        samples_per_bin=32768,
    )
    dqi_reuse = dc.exact_dqi_decoder_stats(12, 35, packed=True, reuse_bm_anc=True)
    dqi_live = dc.exact_dqi_decoder_stats(12, 35, packed=True, reuse_bm_anc=False)

    h1, signs, l_mats = localized_chemistry_leaves(54, 12, xi=2.0, seed=54)
    fact54 = dff.factorize_from_leaves(h1, signs, l_mats, n_elec=54, apply_shift=True)
    sweep54 = dff.pareto_sweep_dfthcsos(
        fact54, e_gap_ha=dft_e_gap, angle_bits_list=(16,), prune_tols=(0.0, 1e-3),
    )

    h1_76, signs_76, l_76 = localized_chemistry_leaves(76, 16, xi=2.0, seed=76, diag_gap=2.8)
    fact76 = dff.factorize_from_leaves(h1_76, signs_76, l_76, n_elec=54, apply_shift=True)
    sweep76 = dff.pareto_sweep_dfthcsos(
        fact76, e_gap_ha=dft_e_gap, angle_bits_list=(14, 16), prune_tols=(0.0, 1e-3, 5e-3),
    )
    best_dft76 = min(sweep76, key=lambda r: (not r["within_err_budget"], r["cost"]))

    best_dqi = dqi_reuse if dqi_reuse.q2_ccx <= dqi_live.q2_ccx else dqi_live
    best_dft = min(sweep54, key=lambda r: (not r["within_err_budget"], r["cost"]))
    # Provisional reference anchored to earlier unoptimized baselines for relative tracking.
    provisional_refs = ls.ReferenceCosts(
        invsqrt=505_440.0,     # 20b initial octave degree-1
        dqi=kmx.dqi_cost(9218, 4_929_216, dqi_eps_upper, invert_r=invert_dqi_r),  # Bennett-8 baseline
        dfthcsos=kmx.dfthcsos_cost(dft_e_gap, fact54.lambda_raw, 12_240, 81),
        source="provisional_frontier_refs",
        invert_dqi_r=invert_dqi_r,
    )
    breakdown = ls.score_metrics(
        inv_q=inv20.stats.num_qubits,
        inv_toff=inv20.stats.ccx_count,
        dqi_q=best_dqi.num_qubits,
        dqi_toff=best_dqi.ccx_count,
        dqi_eps_upper=dqi_eps_upper,
        dft_q=best_dft["max_angle_qubits"],
        dft_toff=best_dft["total_angle_ccx"],
        dft_e_gap=dft_e_gap,
        dft_lambda=fact54.lambda_shifted,
        refs=provisional_refs,
        max_angle_qubits=best_dft["max_angle_qubits"],
        n_angle_circuits=fact54.n_leaves,
    )
    return {
        "invsqrt_16b": {"Q": inv16.stats.num_qubits, "CCX": inv16.stats.ccx_count, "Q_CCX": inv16.vqcc_cost},
        "invsqrt_20b_deg2": {"Q": inv20.stats.num_qubits, "CCX": inv20.stats.ccx_count, "Q_CCX": inv20.vqcc_cost},
        "dqi_rs4095_reuse_bm": {"Q": dqi_reuse.num_qubits, "CCX": dqi_reuse.ccx_count, "Q2_CCX": dqi_reuse.q2_ccx},
        "dqi_rs4095_live_bm": {"Q": dqi_live.num_qubits, "CCX": dqi_live.ccx_count, "Q2_CCX": dqi_live.q2_ccx},
        "dfthcsos_m54": {
            "lambda_raw": fact54.lambda_raw,
            "lambda_shifted": fact54.lambda_shifted,
            "best_entry": best_dft,
        },
        "dfthcsos_m76": {
            "lambda_raw": fact76.lambda_raw,
            "lambda_shifted": fact76.lambda_shifted,
            "best_entry": best_dft76,
        },
        "score_vs_provisional_refs": asdict(breakdown),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    rep = run_official_scale_report()
    if args.as_json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"invsqrt16={rep['invsqrt_16b']['Q_CCX']:,.0f} | "
            f"invsqrt20_d2={rep['invsqrt_20b_deg2']['Q_CCX']:,.0f} | "
            f"dqi_Q={rep['dqi_rs4095_reuse_bm']['Q']} Q2T={rep['dqi_rs4095_reuse_bm']['Q2_CCX']:.3e} | "
            f"dft54_cost={rep['dfthcsos_m54']['best_entry']['cost']:.3e} | "
            f"dft76_Q={rep['dfthcsos_m76']['best_entry']['max_angle_qubits']} CCX={rep['dfthcsos_m76']['best_entry']['total_angle_ccx']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
