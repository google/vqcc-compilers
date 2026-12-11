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

"""Unit & integration tests for local_score.py (exact .kmx parsing + elasticity + .zip)."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

import dfthcsos_factorizer as dff
import gf2_tower12 as g12
import invsqrt_compiler as isc
import kickmix_bridge as kmx
import local_score as ls
import package_submission as pkg


def test_parse_kmx_counts_matches_cirq_to_kmx() -> None:
    circ, regs = g12.build_gf4096_inv_circuit()
    text, stats = kmx.cirq_to_kmx(circ, registers=regs)
    parsed = ls.parse_kmx_counts(text)
    assert parsed.num_qubits == stats.num_qubits == 42
    assert parsed.toffolis == stats.ccx_count == 102
    assert parsed.cx_gates == stats.cx_count
    assert parsed.x_gates == stats.x_count
    assert parsed.t_gates == 0
    assert parsed.num_ops == stats.num_ops


def test_elasticities_match_finite_differences() -> None:
    refs = ls.ReferenceCosts(invsqrt=1e6, dqi=1e12, dfthcsos=1e8, invert_dqi_r=True)
    base = ls.score_metrics(
        inv_q=100, inv_toff=2000,
        dqi_q=4787, dqi_toff=1_739_080, dqi_eps_upper=0.05,
        dft_q=96, dft_toff=5000, dft_e_gap=4.0, dft_lambda=60.0,
        refs=refs,
    )
    assert math.isclose(base.elasticities["dqi_Q"], -2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(base.elasticities["invsqrt_Q"], -1.0 / 3.0, rel_tol=1e-12)

    # Check numerical finite difference for dfthcsos_Lambda & dqi_eps.
    h = 1e-5
    bump_lam = ls.score_metrics(
        inv_q=100, inv_toff=2000,
        dqi_q=4787, dqi_toff=1_739_080, dqi_eps_upper=0.05,
        dft_q=96, dft_toff=5000, dft_e_gap=4.0, dft_lambda=60.0 * (1.0 + h),
        refs=refs,
    )
    fd_lam = ls.delta_log_score(base, bump_lam) / math.log(1.0 + h)
    assert math.isclose(fd_lam, base.elasticities["dfthcsos_Lambda"], rel_tol=1e-4)

    bump_eps = ls.score_metrics(
        inv_q=100, inv_toff=2000,
        dqi_q=4787, dqi_toff=1_739_080, dqi_eps_upper=0.05 * (1.0 + h),
        dft_q=96, dft_toff=5000, dft_e_gap=4.0, dft_lambda=60.0,
        refs=refs,
    )
    fd_eps = ls.delta_log_score(base, bump_eps) / math.log(1.0 + h)
    assert math.isclose(fd_eps, base.elasticities["dqi_eps"], rel_tol=1e-4)


def test_score_submission_zip_end_to_end_and_polarity_toggle(tmp_path: Path) -> None:
    inv_comp = isc.compile_invsqrt(
        isc.InvSqrtConfig(in_frac_bits=8, out_frac_bits=8, addr_bits=4, guard_bits=2)
    )
    inv_p = tmp_path / "invsqrt.kmx"
    inv_p.write_text(inv_comp.kmx_text, encoding="utf-8")

    dqi_circ, dqi_regs = g12.build_gf4096_inv_circuit()
    dqi_kmx, _ = kmx.cirq_to_kmx(dqi_circ, registers=dqi_regs)
    dqi_p = tmp_path / "dqi.kmx"
    dqi_p.write_text(dqi_kmx, encoding="utf-8")

    rng = np.random.default_rng(30)
    m = 6
    h1r = rng.standard_normal((m, m))
    h1 = 0.5 * (h1r + h1r.T) + np.eye(m)
    a = rng.standard_normal((m, m))
    lt = 0.5 * (a + a.T) + np.eye(m)
    eri = np.einsum("pq,rs->pqrs", lt, lt)
    fact = dff.double_factorize_with_shift(h1, eri, n_elec=4, max_leaves=2)
    bundle = dff.export_dfthcsos_bundle(tmp_path / "dfthcsos", fact, angle_bits=12)

    zp = tmp_path / "sub.zip"
    pkg.build_submission_zip(zp, inv_p, dqi_p, bundle["angle_paths"], bundle["npz_path"])

    refs_num = ls.ReferenceCosts(invsqrt=1e5, dqi=1e6, dfthcsos=1e5, invert_dqi_r=False)
    refs_den = ls.ReferenceCosts(invsqrt=1e5, dqi=1e6, dfthcsos=1e5, invert_dqi_r=True)
    s_num = ls.score_submission_zip(zp, refs_num, dqi_eps_upper=0.05, dft_e_gap=1.0, dft_lambda=fact.lambda_shifted)
    s_den = ls.score_submission_zip(zp, refs_den, dqi_eps_upper=0.05, dft_e_gap=1.0, dft_lambda=fact.lambda_shifted)
    assert s_num.geometric_mean > 0
    assert s_den.geometric_mean > 0
    assert s_num.dqi_cost != s_den.dqi_cost
    assert s_num.max_angle_qubits <= 128
    assert s_num.n_angle_circuits == fact.n_leaves

    with pytest.raises(ValueError):
        ls.ReferenceCosts(invsqrt=0.0, dqi=1.0, dfthcsos=1.0)
