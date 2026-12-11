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

"""End-to-end tests for `benchmark_suite.py` (3-benchmark .zip dry run + official-scale report)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

import benchmark_suite as bs
import invsqrt_compiler as isc
import local_score as ls


@pytest.mark.parametrize("dqi_reuse_bm_anc", [True, False])
def test_build_vqcc_submission_e2e_zip_and_score(tmp_path: Path, dqi_reuse_bm_anc: bool) -> None:
    """Compile all 3 real gate-level circuits, assemble .zip, validate <=128Q, and score."""
    inv_cfg = isc.InvSqrtConfig(
        in_frac_bits=6,
        out_frac_bits=6,
        addr_bits=3,
        guard_bits=2,
        binning="octave",
        degree=2,
    )
    zip_path = tmp_path / "vqcc_dryrun.zip"
    res = bs.build_vqcc_submission(
        work_dir=tmp_path / "work",
        out_zip=zip_path,
        invsqrt_cfg=inv_cfg,
        dqi_m=4,
        dqi_t=1,
        dqi_reuse_bm_anc=dqi_reuse_bm_anc,
        dft_orbitals=8,
        dft_n_elec=4,
        dft_leaves=4,
        dft_angle_bits=14,
        dft_prune_tol=1e-4,
        invsqrt_samples_per_bin=64,
    )
    assert res.validation["ok"] is True
    assert res.validation["errors"] == []
    assert res.validation["n_angle_circuits"] == 4
    assert res.validation["max_angle_kmx_qubits"] <= 128
    assert res.score.geometric_mean == pytest.approx(1.0, rel=1e-9)
    assert res.score.elasticities["dqi_Q"] == pytest.approx(-2.0 / 3.0)
    assert res.dfthcsos_lambda_shifted < 1e4 and res.dfthcsos_lambda_eff > 0.0

    # Comparing against higher reference yields > 1.0 geometric mean cleanly.
    higher_refs = ls.ReferenceCosts(
        invsqrt=res.score.invsqrt_cost * 2.0,
        dqi=res.score.dqi_cost * 2.0,
        dfthcsos=res.score.dfthcsos_cost * 2.0,
        source="scaled_2x",
    )
    res2 = ls.score_submission_zip(
        zip_path,
        refs=higher_refs,
        dqi_eps_upper=0.05,
        dft_e_gap=1.0,
        dft_lambda=res.dfthcsos_lambda_shifted,
    )
    assert res2.geometric_mean == pytest.approx(2.0, rel=1e-9)


def test_run_official_scale_report_frontier() -> None:
    """Verify full-scale scoreboard builds cleanly across invsqrt20_d2, RS(4095), and FeMoCo-54."""
    rep = bs.run_official_scale_report()
    assert rep["invsqrt_16b"]["Q_CCX"] == 122_450.0
    assert rep["invsqrt_20b_deg2"]["Q_CCX"] == 269_242.0
    assert rep["dqi_rs4095_reuse_bm"]["Q"] == 3805
    assert rep["dqi_rs4095_reuse_bm"]["Q2_CCX"] < rep["dqi_rs4095_live_bm"]["Q2_CCX"]
    assert rep["dfthcsos_m54"]["lambda_shifted"] < rep["dfthcsos_m54"]["lambda_raw"]
    assert rep["dfthcsos_m54"]["best_entry"]["max_angle_qubits"] <= 128
    assert rep["dfthcsos_m54"]["best_entry"]["pruned_fraction"] > 0.30
    assert rep["dfthcsos_m54"]["best_entry"]["total_angle_ccx"] <= 4724
    assert rep["dfthcsos_m76"]["lambda_shifted"] < rep["dfthcsos_m76"]["lambda_raw"]
    assert rep["dfthcsos_m76"]["best_entry"]["max_angle_qubits"] <= 128
    assert rep["dfthcsos_m76"]["best_entry"]["within_err_budget"]
    assert rep["dfthcsos_m76"]["best_entry"]["pruned_fraction"] >= 0.65
    assert rep["dfthcsos_m76"]["best_entry"]["total_angle_ccx"] <= 9500
    assert rep["dfthcsos_m76"]["best_entry"]["cost"] <= 1.35e8
    assert rep["score_vs_provisional_refs"]["dfthcsos_ratio"] >= 2.12
    assert rep["score_vs_provisional_refs"]["geometric_mean"] >= 3.44
