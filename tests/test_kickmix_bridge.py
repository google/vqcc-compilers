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

"""Tests for clean-room Kickmix (.kmx) exporter and Kaggle VQCC cost formulas."""

import math
import cirq
import pytest

import cirq_gf2_tower as cgt
import kickmix_bridge as kb
import rs_decoder_cost as rs


def test_cirq_to_kmx_inc3_roundtrip():
    qs = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CCX(qs[0], qs[1], qs[2]), cirq.CX(qs[0], qs[1]), cirq.X(qs[0]))
    kmx, stats = kb.cirq_to_kmx(c, registers={"target": qs})
    assert stats.num_qubits == 3
    assert (stats.x_count, stats.cx_count, stats.ccx_count) == (1, 1, 1)
    assert 'REGISTER r0 "target"' in kmx
    for x in range(8):
        assert kb.simulate_reversible_kmx(kmx, x) == (x + 1) % 8


def test_gf16_mul_and_inv_kmx_exact_parity():
    gf = rs.GF2m(4)
    c_mul, regs_m = cgt.build_karatsuba_mul_circuit(4)
    kmx, stats = kb.cirq_to_kmx(
        c_mul, registers={"a": regs_m["a"], "b": regs_m["b"], "c": regs_m["c"]}
    )
    assert stats.ccx_count == 9
    assert stats.num_qubits == 12
    # Exhaustive check over all 256 (a, b) pairs in GF(2^4).
    for av in range(16):
        for bv in range(16):
            init = av | (bv << 4)
            out = kb.simulate_reversible_kmx(kmx, init)
            assert (out & 15) == av
            assert ((out >> 4) & 15) == bv
            assert ((out >> 8) & 15) == gf.mul(av, bv)

    c_inv, regs_i = cgt.build_tower_inv_circuit(4)
    a_key = "a" if "a" in regs_i else next(iter(regs_i))
    out_key = "out" if "out" in regs_i else "inv"
    kmx_inv, st_inv = kb.cirq_to_kmx(
        c_inv, registers={"a": regs_i[a_key], "out": regs_i[out_key], "anc": regs_i["anc"]}
    )
    assert st_inv.ccx_count == 12
    for xv in range(16):
        res = kb.simulate_reversible_kmx(kmx_inv, xv)
        assert (res & 15) == xv
        exp_inv = 0 if xv == 0 else gf.inv(xv)
        assert ((res >> 4) & 15) == exp_inv
        assert (res >> 8) == 0  # clean ancillas restored to |0>


def test_rs15_t2_monolithic_decoder_kmx_export():
    circ, regs = cgt.build_rs_t2_decoder_circuit(4)
    kmx, stats = kb.cirq_to_kmx(circ)
    assert stats.ccx_count == 472
    assert stats.num_qubits == 105
    assert kmx.count("\nCCX ") + (1 if kmx.startswith("CCX ") else 0) == 472


def test_dfthcsos_128_qubit_hard_cap_enforced():
    qs = cirq.LineQubit.range(kb.DFTHCSOS_MAX_ANGLE_QUBITS + 1)
    c = cirq.Circuit(cirq.X(qs[0]), cirq.X(qs[-1]))
    with pytest.raises(ValueError, match="exceeds hard limit"):
        kb.cirq_to_kmx(c, registers={"ang": qs}, max_qubits=kb.DFTHCSOS_MAX_ANGLE_QUBITS)


def test_kaggle_cost_formulas():
    assert kb.invsqrt_cost(100, 50, 8) == pytest.approx(5200.0)
    assert kb.dqi_r_penalty(0.0) == pytest.approx(math.log(4.0))
    assert kb.dqi_r_penalty(0.1) < kb.dqi_r_penalty(0.0)
    assert kb.dqi_cost(100, 1000, 0.01) / kb.dqi_cost(50, 1000, 0.01) == pytest.approx(4.0)
    assert kb.dfthcsos_lambda_eff(4.0, 50.0) == pytest.approx(math.sqrt(4.0 * 96.0))
    assert kb.dfthcsos_cost(4.0, 50.0, 100, 50) == pytest.approx(math.sqrt(384.0) * 5000.0)
    assert kb.geometric_mean_score([8.0, 80.0, 50.0]) == pytest.approx(32000.0 ** (1.0 / 3.0))


def test_package_submission_zip_valid_and_rejects_over_128q(tmp_path):
    import numpy as np
    import package_submission as ps

    inv_p = tmp_path / "inv.kmx"
    dqi_p = tmp_path / "dqi.kmx"
    ang0 = tmp_path / "a0.kmx"
    ang1 = tmp_path / "a1.kmx"
    npz_p = tmp_path / "sub.npz"
    for p in (inv_p, dqi_p, ang0, ang1):
        p.write_text("X q0\nCX q0 q1\n")
    np.savez(
        npz_p,
        U=np.eye(2),
        W=np.ones(2),
        H2_I=np.zeros((2, 2)),
        H1_I=np.zeros((2, 2)),
        Hsym_lower=np.zeros(1),
        tree_edges=np.array([[0, 1]]),
    )
    out_zip = tmp_path / "valid.zip"
    rep = ps.build_submission_zip(out_zip, inv_p, dqi_p, [ang0, ang1], npz_p)
    assert rep["ok"] is True
    assert rep["n_angle_circuits"] == 2
    assert rep["max_angle_kmx_qubits"] == 2

    # 129-qubit angle circuit must be rejected.
    wide = tmp_path / "wide.kmx"
    wide.write_text("\n".join(f"X q{i}" for i in range(129)) + "\n")
    with pytest.raises(ValueError, match="hard cap 128"):
        ps.build_submission_zip(tmp_path / "bad.zip", inv_p, dqi_p, [wide], npz_p)

