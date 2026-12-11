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

"""Gate-level Cirq verification tests for zero-ancilla Karatsuba mul & clean tower inv."""

from __future__ import annotations

import cirq
import numpy as np
import pytest

import cirq_gf2_tower as cgt
import rs_decoder_cost as rs


def _pack(state: dict[cirq.Qid, int], qs: list[cirq.Qid]) -> int:
    return sum((state[q] & 1) << i for i, q in enumerate(qs))


def _unpack(val: int, qs: list[cirq.Qid]) -> dict[cirq.Qid, int]:
    return {q: (val >> i) & 1 for i, q in enumerate(qs)}


@pytest.mark.parametrize("m,exp_ccx", [(4, 9), (6, 15), (8, 27)])
def test_karatsuba_mul_cirq_exact_zero_ancilla(m: int, exp_ccx: int):
    gf = rs.GF2m(m)
    circ, regs = cgt.build_karatsuba_mul_circuit(m)
    st = cgt.circuit_stats("mul", m, circ, len(regs["anc"]))
    assert st.ccx_count == exp_ccx
    assert st.ancilla_qubits == 0
    assert st.total_qubits == 3 * m

    rng = np.random.default_rng(100 + m)
    pairs = (
        [(a, b) for a in range(gf.size) for b in range(gf.size)]
        if m == 4
        else [(int(rng.integers(0, gf.size)), int(rng.integers(0, gf.size))) for _ in range(120)]
    )
    for a, b in pairs:
        c_init = (a * 3 + b * 5) & gf.mask
        init = {**_unpack(a, regs["a"]), **_unpack(b, regs["b"]), **_unpack(c_init, regs["c"])}
        out = cgt.simulate_classical_reversible(circ, init)
        assert _pack(out, regs["a"]) == a
        assert _pack(out, regs["b"]) == b
        assert _pack(out, regs["c"]) == (c_init ^ gf.mul(a, b))


@pytest.mark.parametrize("m,max_ccx,exp_anc", [(4, 12, 2), (6, 30, 6), (8, 66, 12)])
def test_tower_inv_cirq_exhaustive_clean_ancillas(m: int, max_ccx: int, exp_anc: int):
    gf = rs.GF2m(m)
    circ, regs = cgt.build_tower_inv_circuit(m)
    st = cgt.circuit_stats("inv", m, circ, len(regs["anc"]))
    assert st.ccx_count <= max_ccx
    assert st.ancilla_qubits == exp_anc
    assert st.total_qubits == 2 * m + exp_anc

    for a in range(gf.size):
        o_init = (a ^ 0x5) & gf.mask
        init = {
            **_unpack(a, regs["a"]),
            **_unpack(o_init, regs["out"]),
            **{q: 0 for q in regs["anc"]},
        }
        out = cgt.simulate_classical_reversible(circ, init)
        expected_inv = 0 if a == 0 else gf.inv(a)
        assert _pack(out, regs["a"]) == a
        assert _pack(out, regs["out"]) == (o_init ^ expected_inv)
        assert _pack(out, regs["anc"]) == 0  # Every ancilla strictly restored to |0>!


def test_cirq_statevector_simulator_matches_gf16_inv():
    """Ground-truth check with Cirq's actual quantum Simulator on GF(2^4) (10 qubits)."""
    gf = rs.GF2m(4)
    circ, regs = cgt.build_tower_inv_circuit(4)
    order = regs["a"] + regs["out"] + regs["anc"]
    sim = cirq.Simulator()
    for a in (0, 1, 2, 7, 13, 15):
        init_bits = [(a >> i) & 1 for i in range(4)] + [0] * 6
        init_idx = sum(bit << (len(order) - 1 - i) for i, bit in enumerate(init_bits))
        res = sim.simulate(circ, qubit_order=order, initial_state=init_idx)
        out_idx = int(np.argmax(np.abs(res.final_state_vector)))
        out_bits = [(out_idx >> (len(order) - 1 - i)) & 1 for i in range(len(order))]
        got_a = sum(out_bits[i] << i for i in range(4))
        got_o = sum(out_bits[4 + i] << i for i in range(4))
        got_anc = sum(out_bits[8 + i] << i for i in range(2))
        assert got_a == a
        assert got_o == (0 if a == 0 else gf.inv(a))
        assert got_anc == 0


@pytest.mark.parametrize("m", [4, 6, 8])
def test_cnot_compression_reduces_cnots_without_changing_ccx(m: int):
    mc_raw, mr = cgt.build_karatsuba_mul_circuit(m, compress=False)
    mc_opt, _ = cgt.build_karatsuba_mul_circuit(m, compress=True)
    sr = cgt.circuit_stats("raw", m, mc_raw, len(mr["anc"]))
    so = cgt.circuit_stats("opt", m, mc_opt, len(mr["anc"]))
    assert so.ccx_count == sr.ccx_count
    assert so.cnot_count < sr.cnot_count

    ic_raw, ir = cgt.build_tower_inv_circuit(m, compress=False)
    ic_opt, _ = cgt.build_tower_inv_circuit(m, compress=True)
    ir_s = cgt.circuit_stats("raw", m, ic_raw, len(ir["anc"]))
    io_s = cgt.circuit_stats("opt", m, ic_opt, len(ir["anc"]))
    assert io_s.ccx_count == ir_s.ccx_count
    assert io_s.cnot_count < ir_s.cnot_count


def test_cirq_rs15_syndrome_zero_ccx_and_omega_zero_ancilla():
    """Gate-level RS(15, 11, t=2) syndrome (0 CCX) + Omega(x) (27 CCX, 0 anc)."""
    import dqi_full_decoder as dfd

    m, t = 4, 2
    gf = rs.GF2m(m)
    n = gf.size - 1
    gen = dfd.rs_generator_poly(gf, 2 * t)

    sc, sregs = cgt.build_rs_syndrome_circuit(m, t)
    s_st = cgt.circuit_stats("rs15_synd", m, sc, 0)
    assert s_st.ccx_count == 0
    assert s_st.ancilla_qubits == 0

    oc, oregs = cgt.build_rs_omega_circuit(m, t)
    o_st = cgt.circuit_stats("rs15_omega", m, oc, 0)
    # t*(t+1)//2 = 3 GF(2^4) muls * 9 CCX = 27 CCX, ZERO ancillas!
    assert o_st.ccx_count == 3 * 9
    assert o_st.ancilla_qubits == 0

    rng = np.random.default_rng(2026)
    for _ in range(15):
        msg = [int(rng.integers(0, gf.size)) for _ in range(n - 2 * t)]
        cw = dfd.rs_encode(gf, msg, 2 * t, gen)
        rx = list(cw)
        for p in rng.choice(n, size=int(rng.integers(0, t + 1)), replace=False):
            rx[int(p)] ^= int(rng.integers(1, gf.size))
        ref_synd = rs.rs_syndromes(gf, rx, 2 * t)

        init_s = {}
        for i, v in enumerate(rx):
            init_s.update(_unpack(v, sregs["rx"][i]))
        for j in range(2 * t):
            init_s.update(_unpack(0, sregs["synd"][j]))
        out_s = cgt.simulate_classical_reversible(sc, init_s)
        got_synd = [_pack(out_s, sregs["synd"][j]) for j in range(2 * t)]
        assert got_synd == ref_synd

        # Verify Omega(x) gate-level circuit against compute_omega.
        sigma = rs.key_eq_bm_cached(gf, got_synd, t) if any(got_synd) else [1]
        sigma_pad = (sigma + [0] * t)[:t]
        ref_omega = dfd.compute_omega(gf, got_synd, sigma, t)
        ref_omega_pad = (ref_omega + [0] * t)[:t]

        init_o = {}
        for j in range(t):
            init_o.update(_unpack(got_synd[j], oregs["synd"][j]))
            init_o.update(_unpack(sigma_pad[j], oregs["sigma"][j]))
            init_o.update(_unpack(0, oregs["omega"][j]))
        out_o = cgt.simulate_classical_reversible(oc, init_o)
        got_omega = [_pack(out_o, oregs["omega"][k]) for k in range(t)]
        assert got_omega == ref_omega_pad


def test_cirq_rs15_chien_exact_roots_and_clean_ancillas():
    """Gate-level RS(15, 11, t=2) Chien search flags exact roots with clean ancillas."""
    import dqi_full_decoder as dfd

    m, t = 4, 2
    gf = rs.GF2m(m)
    n = gf.size - 1
    gen = dfd.rs_generator_poly(gf, 2 * t)

    cc, cregs = cgt.build_rs_chien_circuit(m, t)
    st = cgt.circuit_stats("rs15_chien", m, cc, len(cregs["anc"]))
    assert st.ccx_count == n * (2 * m - 3)
    assert st.ancilla_qubits == m + (m - 2)

    rng = np.random.default_rng(77)
    for _ in range(12):
        msg = [int(rng.integers(0, gf.size)) for _ in range(n - 2 * t)]
        cw = dfd.rs_encode(gf, msg, 2 * t, gen)
        rx = list(cw)
        err_pos = sorted(int(x) for x in rng.choice(n, size=int(rng.integers(1, t + 1)), replace=False))
        for p in err_pos:
            rx[p] ^= int(rng.integers(1, gf.size))
        synd = rs.rs_syndromes(gf, rx, 2 * t)
        sigma = rs.key_eq_bm_cached(gf, synd, t)
        sigma_pad = (sigma + [0] * (t + 1))[: t + 1]

        init = {}
        for j, v in enumerate(sigma_pad):
            init.update(_unpack(v, cregs["sigma"][j]))
        for q in cregs["hit"] + cregs["anc"]:
            init[q] = 0
        out = cgt.simulate_classical_reversible(cc, init)
        got_pos = [i for i, q in enumerate(cregs["hit"]) if out[q] == 1]
        assert got_pos == err_pos
        assert _pack(out, cregs["anc"]) == 0


def test_cirq_rs15_end_to_end_syndrome_chien_omega_forney_recovery():
    """Full RS(15,11,t=2) codeword recovery chaining all 4 executable Cirq blocks."""
    import dqi_full_decoder as dfd

    m, t = 4, 2
    gf = rs.GF2m(m)
    n = gf.size - 1
    gen = dfd.rs_generator_poly(gf, 2 * t)

    sc, sregs = cgt.build_rs_syndrome_circuit(m, t)
    cc, cregs = cgt.build_rs_chien_circuit(m, t)
    oc, oregs = cgt.build_rs_omega_circuit(m, t)
    fc_raw, _ = cgt.build_rs_forney_eval_circuit(m, t, compress=False)
    fc, fregs = cgt.build_rs_forney_eval_circuit(m, t, compress=True)
    fst_raw = cgt.circuit_stats("rs15_forney_raw", m, fc_raw, len(fregs["anc"]))
    fst = cgt.circuit_stats("rs15_forney", m, fc, len(fregs["anc"]))
    # Uncompressed shared-ancilla reversal: 15 * (2*(9 + 9) + 4) = 600 CCX (vs 690 eager = -13.0%).
    assert fst_raw.ccx_count == n * (2 * (9 + 9) + m)
    # For t=2, sigma'(x) = sigma[1] is position-invariant! Our commuting peephole pass AUTOMATICALLY
    # cancels 14 adjacent (inv_fwd^dag, inv_fwd) pairs (14 * 18 = 252 CCX) -> 348 CCX (-42.0%)!
    assert fst.ccx_count == fst_raw.ccx_count - (n - 1) * 2 * 9
    assert fst.ancilla_qubits == 4 * m + 2

    rng = np.random.default_rng(2027)
    for n_err in (0, 1, 2, 2, 2, 1, 2, 2):
        msg = [int(rng.integers(0, gf.size)) for _ in range(n - 2 * t)]
        cw = dfd.rs_encode(gf, msg, 2 * t, gen)
        rx = list(cw)
        if n_err > 0:
            for p in rng.choice(n, size=n_err, replace=False):
                rx[int(p)] ^= int(rng.integers(1, gf.size))

        # 1. Cirq Syndrome (0 CCX)
        st_s = {**{q: v for i, w in enumerate(rx) for q, v in _unpack(w, sregs["rx"][i]).items()},
                **{q: 0 for j in range(2 * t) for q in sregs["synd"][j]}}
        out_s = cgt.simulate_classical_reversible(sc, st_s)
        synd = [_pack(out_s, sregs["synd"][j]) for j in range(2 * t)]

        # 2. Key Equation (classical verified bm_cached)
        sigma = rs.key_eq_bm_cached(gf, synd, t) if any(synd) else [1]
        sigma_pad = (sigma + [0] * (t + 1))[: t + 1]

        # 3. Cirq Chien Search (75 CCX)
        st_c = {**{q: v for j, w in enumerate(sigma_pad) for q, v in _unpack(w, cregs["sigma"][j]).items()},
                **{q: 0 for q in cregs["hit"] + cregs["anc"]}}
        out_c = cgt.simulate_classical_reversible(cc, st_c)
        hits = [out_c[q] for q in cregs["hit"]]
        assert _pack(out_c, cregs["anc"]) == 0

        # 4a. Cirq Omega(x) (27 CCX, 0 ancillas)
        st_o = {**{q: v for j in range(t) for q, v in _unpack(synd[j], oregs["synd"][j]).items()},
                **{q: v for j in range(t) for q, v in _unpack(sigma_pad[j], oregs["sigma"][j]).items()},
                **{q: 0 for j in range(t) for q in oregs["omega"][j]}}
        out_o = cgt.simulate_classical_reversible(oc, st_o)
        omega = [_pack(out_o, oregs["omega"][j]) for j in range(t)]

        # 4b. Cirq Forney Error Correction (600 CCX, shared-ancilla clean reversal)
        st_f = {**{q: v for j in range(t) for q, v in _unpack(omega[j], fregs["omega"][j]).items()},
                **{q: v for j in range(t + 1) for q, v in _unpack(sigma_pad[j], fregs["sigma"][j]).items()},
                **{fregs["hit"][i]: hits[i] for i in range(n)},
                **{q: v for i, w in enumerate(rx) for q, v in _unpack(w, fregs["rx"][i]).items()},
                **{q: 0 for q in fregs["anc"]}}
        out_f = cgt.simulate_classical_reversible(fc, st_f)
        corrected = [_pack(out_f, fregs["rx"][i]) for i in range(n)]
        assert corrected == cw
        assert _pack(out_f, fregs["anc"]) == 0


def test_cirq_rs63_forney_t4_exact_recovery_and_clean_ancillas():
    """Verify Stage 4 virtual-permutation Forney circuit on RS(63,55,t=4) (4,398+ gates)."""
    import dqi_full_decoder as dfd

    m, t = 6, 4
    gf = rs.GF2m(m)
    n = gf.size - 1
    gen = dfd.rs_generator_poly(gf, 2 * t)
    fc, fregs = cgt.build_rs_forney_eval_circuit(m, t, compress=True)
    fst = cgt.circuit_stats("rs63_forney_t4", m, fc, len(fregs["anc"]))
    assert fst.ccx_count == n * (2 * (21 + 15) + m)
    assert fst.ancilla_qubits == 4 * m + 6
    assert fst.cnot_count < 30000

    rng = np.random.default_rng(6304)
    for n_err in (0, 2, 4):
        msg = [int(rng.integers(0, gf.size)) for _ in range(n - 2 * t)]
        cw = dfd.rs_encode(gf, msg, 2 * t, gen)
        rx = list(cw)
        err_pos = set()
        if n_err > 0:
            err_pos = {int(p) for p in rng.choice(n, size=n_err, replace=False)}
            for p in err_pos:
                rx[p] ^= int(rng.integers(1, gf.size))
        synd = rs.rs_syndromes(gf, rx, 2 * t)
        sigma = rs.key_eq_bm_cached(gf, synd, t) if any(synd) else [1]
        sigma_pad = (sigma + [0] * (t + 1))[: t + 1]
        omega_pad = (dfd.compute_omega(gf, synd, sigma, t) + [0] * t)[:t]
        hits = [1 if i in err_pos else 0 for i in range(n)]
        st_f = {
            **{q: v for j in range(t) for q, v in _unpack(omega_pad[j], fregs["omega"][j]).items()},
            **{q: v for j in range(t + 1) for q, v in _unpack(sigma_pad[j], fregs["sigma"][j]).items()},
            **{fregs["hit"][i]: hits[i] for i in range(n)},
            **{q: v for i, w in enumerate(rx) for q, v in _unpack(w, fregs["rx"][i]).items()},
            **{q: 0 for q in fregs["anc"]},
        }
        out_f = cgt.simulate_classical_reversible(fc, st_f)
        assert [_pack(out_f, fregs["rx"][i]) for i in range(n)] == cw
        assert _pack(out_f, fregs["anc"]) == 0


def test_cirq_rs63_and_rs255_compacted_forney_beats_naive_with_clean_ancillas():
    """Compacted Stage 4 Forney cuts RS(255,247,t=4) CCX 37,230 -> ~19.2k (1.94x!) & RS(63) CNOTs -40%."""
    import dqi_full_decoder as dfd

    for m, t, max_ccx, exp_anc, n_trials in [(6, 4, 5450, 93, 4), (8, 4, 20100, 127, 2)]:
        gf = rs.GF2m(m)
        n = gf.size - 1
        gen = dfd.rs_generator_poly(gf, 2 * t)
        fc, fregs = cgt.build_rs_forney_compacted_circuit(m, t, compress=False)
        fst = cgt.circuit_stats(f"rs{n}_forney_compacted", m, fc, len(fregs["anc"]))
        assert fst.ccx_count <= max_ccx
        assert fst.ancilla_qubits == exp_anc

        rng = np.random.default_rng(5300 + m)
        for idx in range(n_trials):
            n_err = 0 if idx == 0 else t
            msg = [int(rng.integers(0, gf.size)) for _ in range(n - 2 * t)]
            cw = dfd.rs_encode(gf, msg, 2 * t, gen)
            rx = list(cw)
            err_pos = set()
            if n_err > 0:
                err_pos = {int(p) for p in rng.choice(n, size=n_err, replace=False)}
                for p in err_pos:
                    rx[p] ^= int(rng.integers(1, gf.size))
            synd = rs.rs_syndromes(gf, rx, 2 * t)
            sigma = rs.key_eq_bm_cached(gf, synd, t) if any(synd) else [1]
            sigma_pad = (sigma + [0] * (t + 1))[: t + 1]
            omega_pad = (dfd.compute_omega(gf, synd, sigma, t) + [0] * t)[:t]
            hits = [1 if i in err_pos else 0 for i in range(n)]
            st_f = {
                **{q: v for j in range(t) for q, v in _unpack(omega_pad[j], fregs["omega"][j]).items()},
                **{q: v for j in range(t + 1) for q, v in _unpack(sigma_pad[j], fregs["sigma"][j]).items()},
                **{fregs["hit"][i]: hits[i] for i in range(n)},
                **{q: v for i, w in enumerate(rx) for q, v in _unpack(w, fregs["rx"][i]).items()},
                **{q: 0 for q in fregs["anc"]},
            }
            out_f = cgt.simulate_classical_reversible(fc, st_f)
            assert [_pack(out_f, fregs["rx"][i]) for i in range(n)] == cw
            assert _pack(out_f, fregs["anc"]) == 0


@pytest.mark.parametrize("m,exp_ccx,exp_anc", [(4, 134, 15), (6, 234, 25), (8, 412, 37)])
def test_cirq_rs_t2_key_eq_exact_and_unconditionally_clean(m: int, exp_ccx: int, exp_anc: int):
    """Single-inversion zero-CSWAP t=2 key-equation circuit over GF(2^m)."""
    import dqi_full_decoder as dfd

    gf = rs.GF2m(m)
    n = gf.size - 1
    gen = dfd.rs_generator_poly(gf, 4)

    kc_raw, _ = cgt.build_rs_t2_key_eq_circuit(m, compress=False)
    kc, kregs = cgt.build_rs_t2_key_eq_circuit(m, compress=True)
    assert cgt.circuit_stats("keq_raw", m, kc_raw, len(kregs["anc"])).ccx_count == exp_ccx
    st = cgt.circuit_stats("keq_opt", m, kc, len(kregs["anc"]))
    assert st.ccx_count <= exp_ccx
    assert st.ancilla_qubits == exp_anc

    rng = np.random.default_rng(300 + m)
    # Correctable error patterns (0, 1, 2 errors) match key_eq_bm_cached exactly.
    for n_err in (0, 1, 1, 2, 2, 2, 2):
        msg = [int(rng.integers(0, gf.size)) for _ in range(n - 4)]
        cw = dfd.rs_encode(gf, msg, 4, gen)
        rx = list(cw)
        if n_err > 0:
            for p in rng.choice(n, size=n_err, replace=False):
                rx[int(p)] ^= int(rng.integers(1, gf.size))
        synd = rs.rs_syndromes(gf, rx, 4)
        ref = rs.key_eq_bm_cached(gf, synd, 2) if any(synd) else [1]
        ref_pad = (ref + [0, 0, 0])[:3]
        init = {
            **{q: v for j in range(4) for q, v in _unpack(synd[j], kregs["synd"][j]).items()},
            **{q: 0 for j in range(3) for q in kregs["sigma"][j]},
            **{q: 0 for q in kregs["anc"]},
        }
        out = cgt.simulate_classical_reversible(kc, init)
        assert [_pack(out, kregs["sigma"][j]) for j in range(3)] == ref_pad
        assert _pack(out, kregs["anc"]) == 0

    # Uncorrectable / arbitrary random syndromes MUST STILL restore all ancillas to |0>!
    for _ in range(5):
        rand_synd = [int(rng.integers(0, gf.size)) for _ in range(4)]
        init = {
            **{q: v for j in range(4) for q, v in _unpack(rand_synd[j], kregs["synd"][j]).items()},
            **{q: 0 for j in range(3) for q in kregs["sigma"][j]},
            **{q: 0 for q in kregs["anc"]},
        }
        out = cgt.simulate_classical_reversible(kc, init)
        assert [_pack(out, kregs["synd"][j]) for j in range(4)] == rand_synd
        assert _pack(out, kregs["anc"]) == 0


def test_cirq_rs15_and_rs63_pure_quantum_t2_decoder_zero_classical_glue():
    """Single monolithic Cirq circuit maps |rx, 0, 0> -> |cw, synd, 0> with 0 classical glue."""
    import dqi_full_decoder as dfd

    for m, exp_raw_ccx, exp_opt_ccx, exp_tot_q, n_trials in [
        (4, 472, 472, 105, 25),
        (6, 1578, 1578, 449, 6),
    ]:
        gf = rs.GF2m(m)
        n = gf.size - 1
        gen = dfd.rs_generator_poly(gf, 4)
        dec_raw, _ = cgt.build_rs_t2_decoder_circuit(m, compress=False)
        dec, regs = cgt.build_rs_t2_decoder_circuit(m, compress=True)
        assert cgt.circuit_stats(f"rs{n}_raw", m, dec_raw, len(regs["anc"])).ccx_count == exp_raw_ccx
        st = cgt.circuit_stats(f"rs{n}_opt", m, dec, len(regs["anc"]))
        # Commuting peephole cancels adjacent 2*(m-2) zero-test ladder pairs across every position!
        assert st.ccx_count == exp_opt_ccx
        assert st.total_qubits == exp_tot_q

        rng = np.random.default_rng(4040 + m)
        err_counts = [0] + [1] * min(5, n_trials // 3) + [2] * (n_trials - 1 - min(5, n_trials // 3))
        for idx, n_err in enumerate(err_counts):
            msg = [int(rng.integers(0, gf.size)) for _ in range(n - 4)]
            cw = dfd.rs_encode(gf, msg, 4, gen)
            rx = list(cw)
            if n_err == 1:
                rx[idx % n] ^= int(rng.integers(1, gf.size))
            elif n_err == 2:
                for p in rng.choice(n, size=2, replace=False):
                    rx[int(p)] ^= int(rng.integers(1, gf.size))
            expected_synd = rs.rs_syndromes(gf, rx, 4)
            init = {
                **{q: v for i, w in enumerate(rx) for q, v in _unpack(w, regs["rx"][i]).items()},
                **{q: 0 for j in range(4) for q in regs["synd"][j]},
                **{q: 0 for q in regs["anc"]},
            }
            out = cgt.simulate_classical_reversible(dec, init)
            assert [_pack(out, regs["rx"][i]) for i in range(n)] == cw
            assert [_pack(out, regs["synd"][j]) for j in range(4)] == expected_synd
            assert _pack(out, regs["anc"]) == 0


def test_cirq_openqasm2_export_and_gate_parity():
    """Verify OpenQASM 2.0 export & exact CCX/CNOT gate parity for executable RS circuits."""
    import cirq

    for name, builder_fn in (
        ("rs15_t2_dec", lambda: cgt.build_rs_t2_decoder_circuit(4, compress=True)),
        ("rs63_t4_compacted", lambda: cgt.build_rs_forney_compacted_circuit(6, 4, compress=True)),
    ):
        circ, regs = builder_fn()
        st = cgt.circuit_stats(name, 4 if "15" in name else 6, circ, len(regs["anc"]))
        qasm = cirq.qasm(circ)
        assert qasm.startswith("// Generated from Cirq") or "OPENQASM 2.0;" in qasm
        assert 'include "qelib1.inc";' in qasm
        lines = [ln.strip() for ln in qasm.splitlines()]
        ccx_lines = sum(1 for ln in lines if ln.startswith("ccx "))
        cx_lines = sum(1 for ln in lines if ln.startswith("cx "))
        assert ccx_lines == st.ccx_count
        assert cx_lines == st.cnot_count


def test_slot_selectors_assume_cnt_lt_t_exact_bound():
    """Verify exact (t-1)-Toffoli binary demux across non-power-of-2 t and clean uncompute."""
    import cirq

    for t in (1, 3, 5, 6, 7):
        nbits = t.bit_length()
        hit = cirq.NamedQubit("hit")
        cnt_q = [cirq.NamedQubit(f"c{b}") for b in range(nbits)]
        out_q = [cirq.NamedQubit(f"o{s}") for s in range(t)]
        pool = [cirq.NamedQubit(f"p{k}") for k in range(max(2, 2 * (t - 1)))]

        ops: list[cirq.Operation] = []
        sel_q, sel_ops = cgt._emit_slot_selectors(
            ops, hit, cnt_q, t, pool, assume_cnt_lt_t=True
        )
        assert sum(1 for op in sel_ops if op.gate == cirq.CCX) == t - 1
        for s in range(t):
            ops.append(cirq.CNOT(sel_q[s], out_q[s]))
        ops.extend(reversed(sel_ops))
        circ = cirq.Circuit(ops)

        for hit_val in (0, 1):
            max_cnt = t if hit_val == 0 else t - 1
            for cnt_val in range(max_cnt + 1):
                init = {hit: hit_val, **{q: 0 for q in out_q + pool}}
                for b in range(nbits):
                    init[cnt_q[b]] = (cnt_val >> b) & 1
                res = cgt.simulate_classical_reversible(circ, init)
                for s in range(t):
                    assert res[out_q[s]] == (1 if hit_val == 1 and cnt_val == s else 0)
                assert all(res[q] == 0 for q in pool)
                assert res[hit] == hit_val


def test_compile_gf_alpha_inv_pow_plan_exact_and_compressed():
    """Verify 0-ancilla GF(2) PLU CNOT+perm compression matches alpha^-j across m in {4,6,8,12}."""
    import cirq

    for m, poly, max_j in ((4, 0x13, 6), (6, 0x43, 10), (8, 0x11D, 16), (12, 0x1053, 35), (12, 0x1099, 12)):
        gf = rs.GF2m(m, poly)
        inv_a = gf.inv(2)
        tot_ops = 0
        for j in range(1, max_j + 1):
            ops_j, perm_j = cgt._compile_gf_alpha_inv_pow_plan(m, poly, j)
            target = gf.pow(inv_a, j)
            tot_ops += len(ops_j)
            assert len(set(perm_j)) == m
            qs = cirq.LineQubit.range(m)
            circ = cirq.Circuit(cirq.CNOT(qs[c], qs[d]) for c, d in ops_j)
            out_qs = [qs[p] for p in perm_j]
            for basis in range(m):
                x_val = 1 << basis
                init = {qs[b]: (x_val >> b) & 1 for b in range(m)}
                res = cgt.simulate_classical_reversible(circ, init)
                got = sum((res[out_qs[b]] & 1) << b for b in range(m))
                assert got == gf.mul(target, x_val)
        if m == 12 and poly == 0x1053:
            assert tot_ops <= 1120  # vs 1890 virtual stepping (-40%+ CX!)


def test_toom3_tower12_spec_and_alpha_inv_pow_plan():
    """Verify native GF(2^4)^3 Toom-3 basis isomorphism, 480-CX mul, and Chien step plans."""
    import cirq

    for poly in (0x1053, 0x1099):
        spec = cgt._toom3_tower12_spec(poly)
        gf = rs.GF2m(12, poly)
        assert spec.apply_phi(1) == 1
        q36 = cirq.LineQubit.range(36)
        m_ops = []
        cgt.emit_toom3_tower12_mul_xor(m_ops, q36[:12], q36[12:24], q36[24:])
        assert sum(1 for op in m_ops if op.gate == cirq.CCX) == 45
        assert sum(1 for op in m_ops if op.gate in (cirq.CX, cirq.CNOT)) <= 480

        rng_vals = (0, 1, 7, 0x2AB, 0xFED, 0x801)
        for a in rng_vals:
            pa = spec.apply_phi(a)
            for b in rng_vals:
                pb = spec.apply_phi(b)
                assert spec.apply_phi(gf.mul(a, b)) == spec.tmul(pa, pb)
                init = {q36[i]: (pa >> i) & 1 for i in range(12)}
                init.update({q36[12 + i]: (pb >> i) & 1 for i in range(12)})
                init.update({q36[24 + i]: 0 for i in range(12)})
                res = cgt.simulate_classical_reversible(cirq.Circuit(m_ops), init)
                got = sum((res[q36[24 + i]] & 1) << i for i in range(12))
                assert got == spec.tmul(pa, pb)

        qs = cirq.LineQubit.range(12)
        for j in (1, 17, 35):
            ops_j, perm_j = cgt._compile_tower12_alpha_inv_pow_plan(poly, j)
            circ = cirq.Circuit(cirq.CNOT(qs[c], qs[d]) for c, d in ops_j)
            out_qs = [qs[p] for p in perm_j]
            alpha_inv_j = gf.pow(gf.inv(2), j)
            for x_val in (1, 0x35A, 0xA91):
                tx = spec.apply_phi(x_val)
                res = cgt.simulate_classical_reversible(
                    circ, {qs[b]: (tx >> b) & 1 for b in range(12)}
                )
                got = sum((res[out_qs[b]] & 1) << b for b in range(12))
                assert got == spec.apply_phi(gf.mul(alpha_inv_j, x_val))

    assert sum(len(cgt._compile_gf_alpha_inv_pow_plan(12, 0x1053, j)[0]) for j in range(1, 36)) <= 1038
    assert sum(len(cgt._compile_tower12_alpha_inv_pow_plan(0x1053, j)[0]) for j in range(1, 36)) <= 1191


def test_toom4_tower12_spec_42_ccx_and_poly_parity():
    """Verify native GF(2^3)^4 Toom-4 tower spec (42 CCX, 602 CX, 0 anc) and 0x1053/0x1099 parity."""
    for poly in (0x1053, 0x1099):
        spec = cgt._toom4_tower12_spec(poly)
        gf = rs.GF2m(12, poly)
        assert spec.apply_phi(1) == 1
        q36 = cirq.LineQubit.range(36)
        m_ops: list[cirq.Operation] = []
        cgt.emit_toom4_tower12_mul_xor(m_ops, q36[:12], q36[12:24], q36[24:])
        assert sum(1 for op in m_ops if op.gate == cirq.CCX) == 42
        assert sum(1 for op in m_ops if op.gate in (cirq.CX, cirq.CNOT)) <= 602

        poly_ops: list[cirq.Operation] = []
        cgt.emit_gf_mul_xor(poly_ops, q36[:12], q36[12:24], q36[24:], 12, poly)
        assert sum(1 for op in poly_ops if op.gate == cirq.CCX) == 42
        assert sum(1 for op in poly_ops if op.gate in (cirq.CX, cirq.CNOT)) <= 700

        rng_vals = (0, 1, 7, 0x2AB, 0xFED, 0x801)
        for a in rng_vals:
            pa = spec.apply_phi(a)
            for b in rng_vals:
                pb = spec.apply_phi(b)
                assert spec.apply_phi(gf.mul(a, b)) == spec.tmul(pa, pb)
                init = {q36[i]: (pa >> i) & 1 for i in range(12)}
                init.update({q36[12 + i]: (pb >> i) & 1 for i in range(12)})
                init.update({q36[24 + i]: 0 for i in range(12)})
                res = cgt.simulate_classical_reversible(cirq.Circuit(m_ops), init)
                got = sum((res[q36[24 + i]] & 1) << i for i in range(12))
                assert got == spec.tmul(pa, pb)

                init_p = {q36[i]: (a >> i) & 1 for i in range(12)}
                init_p.update({q36[12 + i]: (b >> i) & 1 for i in range(12)})
                init_p.update({q36[24 + i]: 0 for i in range(12)})
                res_p = cgt.simulate_classical_reversible(cirq.Circuit(poly_ops), init_p)
                got_p = sum((res_p[q36[24 + i]] & 1) << i for i in range(12))
                assert got_p == gf.mul(a, b)
