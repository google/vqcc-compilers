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

"""Gate-level bit-sliced & exact-count verification tests for dqi_compiler.py."""

from __future__ import annotations

import cirq
import numpy as np
import pytest

import dqi_compiler as dc
import gf2_tower12 as g12
import kickmix_bridge as kmx
import reversible_bm_12 as rbm


def _encode_error_syndrome(
    gf: rbm.FastGF2m, two_t: int, errs: list[tuple[int, int]]
) -> list[int]:
    """Compute RS syndrome S[k] = sum_i e_i * alpha^(pos_i * (k + 1)) for k=0..2t-1."""
    synd = [0] * two_t
    for pos, val in errs:
        x = gf.pow_alpha(pos)
        cur = val
        for k in range(two_t):
            cur = gf.mul(cur, x)
            synd[k] ^= cur
    return synd


@pytest.mark.parametrize("w", [1, 2, 3, 4])
def test_le_const_and_reflect_l_exhaustive(w: int) -> None:
    """Exhaustively verify constant comparator and conditional involution on all L."""
    mod = 1 << w
    for bound in range(mod + 1):
        l_q = cirq.LineQubit.range(w)
        out_q = cirq.LineQubit(w)
        scr = cirq.LineQubit.range(w + 1, 2 * w + 1)
        ops: list[cirq.Operation] = []
        dc._emit_le_const_xor(ops, l_q, bound, out_q, scr)
        circ = cirq.Circuit(ops)
        init = np.zeros((2 * w + 1, 1), dtype=np.uint64)
        for lv in range(mod):
            for b in range(w):
                if (lv >> b) & 1:
                    init[b, 0] |= np.uint64(1 << lv)
        end = g12.simulate_circuit_bitsliced(circ, init)
        mask = np.uint64((1 << mod) - 1)
        for lv in range(mod):
            got_out = int((end[w, 0] >> np.uint64(lv)) & np.uint64(1))
            assert got_out == (1 if lv <= bound else 0)
        assert np.all((end[w + 1 :, 0] & mask) == 0)

    for r in range(1, mod):
        ctrl = cirq.LineQubit(0)
        l_q = cirq.LineQubit.range(1, 1 + w)
        scr = cirq.LineQubit.range(1 + w, 1 + 2 * w)
        ops = []
        dc._emit_cond_reflect_l(ops, ctrl, l_q, r, scr)
        circ = cirq.Circuit(ops)
        n_cases = 2 * mod
        init = np.zeros((1 + 2 * w, 1), dtype=np.uint64)
        for idx in range(n_cases):
            c_val = idx & 1
            lv = idx >> 1
            if c_val:
                init[0, 0] |= np.uint64(1 << idx)
            for b in range(w):
                if (lv >> b) & 1:
                    init[1 + b, 0] |= np.uint64(1 << idx)
        end = g12.simulate_circuit_bitsliced(circ, init)
        mask = np.uint64((1 << n_cases) - 1)
        for idx in range(n_cases):
            c_val = idx & 1
            lv = idx >> 1
            got_l = 0
            for b in range(w):
                if (end[1 + b, 0] >> np.uint64(idx)) & np.uint64(1):
                    got_l |= 1 << b
            exp_l = (r + 1 - lv) % mod if c_val else lv
            assert got_l == exp_l
        assert np.all((end[1 + w :, 0] & mask) == 0)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize(
    "m,t,n_rand",
    [
        (4, 1, 64),
        (4, 2, 128),
        (4, 3, 64),
        (6, 2, 64),
        (8, 2, 32),
        (12, 1, 32),
        (12, 2, 32),
    ],
)
def test_delta_log_bm_matches_reference_and_clean_ancillas(
    m: int, t: int, n_rand: int, packed: bool
) -> None:
    """Bit-sliced check on 0..t-error RS syndromes AND random uncorrectable vectors."""
    poly = dc.DEFAULT_PRIMITIVE_POLYS[m]
    gf = rbm.FastGF2m(m, poly)
    comp = dc.compile_delta_log_bm(
        m, t, poly=poly, emit_kmx=(m == 4 and t <= 2), packed=packed
    )

    # Exact analytic stats must match compiled Cirq gate counts identically.
    exact = dc.exact_delta_log_bm_stats(m, t, poly=poly, packed=packed)
    assert comp.stats == exact

    rng = np.random.default_rng(1000 * m + t)
    syndromes: list[list[int]] = [[0] * (2 * t)]  # zero syndrome
    # Valid 1..t error RS syndromes.
    for wt in range(1, t + 1):
        for _ in range(4):
            pos = rng.choice(gf.order, size=wt, replace=False)
            vals = rng.integers(1, gf.size, size=wt)
            errs = [(int(p), int(v)) for p, v in zip(pos, vals)]
            syndromes.append(_encode_error_syndrome(gf, 2 * t, errs))
    # Adversarial edge patterns (leading zeros, single nonzero entries).
    for k in range(2 * t):
        s = [0] * (2 * t)
        s[k] = int(rng.integers(1, gf.size))
        syndromes.append(s)
    # Random (predominantly uncorrectable!) syndromes testing unconditional bijectivity.
    for _ in range(n_rand):
        syndromes.append([int(x) for x in rng.integers(0, gf.size, size=2 * t)])

    out_seed = [
        [int(x) for x in rng.integers(0, gf.size, size=t)] for _ in range(len(syndromes))
    ]
    got, clean = dc.simulate_delta_log_bm_bitsliced(comp, syndromes, out_seed=out_seed)
    assert clean, f"Syndrome modified or ancilla leaked for m={m}, t={t}"

    for idx, synd in enumerate(syndromes):
        ref_sigma, ref_clean = rbm.rev_bm_solve_and_uncompute(gf, synd, t)
        assert ref_clean
        unmasked = [got[idx][j] ^ out_seed[idx][j] for j in range(t)]
        assert unmasked == ref_sigma[1 : t + 1], (
            f"Mismatch for m={m}, t={t}, case={idx}, synd={synd}: "
            f"got={unmasked}, ref={ref_sigma[1:t+1]}"
        )


def test_delta_log_bm_kmx_export_and_gf16_t1_exhaustive() -> None:
    """Verify Kickmix (.kmx) stats parity and EXHAUSTIVE all 256 syndromes on GF(16), t=1."""
    poly = dc.DEFAULT_PRIMITIVE_POLYS[4]
    gf = rbm.FastGF2m(4, poly)
    comp = dc.compile_delta_log_bm(4, 1, poly=poly, emit_kmx=True)
    assert comp.kmx_text is not None
    kmx_text2, kmx_stats = kmx.cirq_to_kmx(comp.circuit, registers=comp.registers)
    assert comp.kmx_text == kmx_text2
    assert kmx_stats.num_qubits == comp.stats.num_qubits
    assert kmx_stats.ccx_count == comp.stats.ccx_count
    assert kmx_stats.cx_count == comp.stats.cx_count
    assert kmx_stats.x_count == comp.stats.x_count
    assert kmx_stats.t_count == 0

    all_synd = [[s0, s1] for s0 in range(16) for s1 in range(16)]
    got, clean = dc.simulate_delta_log_bm_bitsliced(comp, all_synd)
    assert clean
    for s, g in zip(all_synd, got):
        ref, _ = rbm.rev_bm_solve_and_uncompute(gf, s, 1)
        assert g == ref[1:2]

    # Cross-check scalar .kmx text simulator directly on representative cases (incl. out_seed).
    for s0, s1, seed in [(0, 0, 5), (0, 7, 11), (3, 9, 0), (15, 1, 13)]:
        init_bits = s0 | (s1 << 4) | (seed << 8)
        end_bits = kmx.simulate_reversible_kmx(comp.kmx_text, init_bits)
        assert (end_bits & 0xF) == s0
        assert ((end_bits >> 4) & 0xF) == s1
        ref, _ = rbm.rev_bm_solve_and_uncompute(gf, [s0, s1], 1)
        assert ((end_bits >> 8) & 0xF) == (seed ^ ref[1])
        assert (end_bits >> 12) == 0


def test_delta_log_bm_official_rs4095_t35_stats() -> None:
    """Verify exact stats on official GF(2^12), t=35: packed saves 909 Q and beats unpacked Q^2*T."""
    st_p = dc.exact_delta_log_bm_stats(12, 35, packed=True)
    st_u = dc.exact_delta_log_bm_stats(12, 35, packed=False)
    assert st_u.num_qubits - st_p.num_qubits == 2 * 35 * 12 + 33 + 12 + 12 + 12  # exact 909 Q saved!
    assert st_p.num_qubits < 3100
    assert st_p.q2_ccx < st_u.q2_ccx
    assert st_p.history_qubits == 61 * 12 + 69
    assert st_p.t_count == 0
    assert st_p.ccx_count > 0

    # Bit-sliced verification of r=3 (t=5) and r=4,5 (t=9, all 15 flag states) in-place clears.
    iaw4 = dc._GFArithEmitter(4, dc.DEFAULT_PRIMITIVE_POLYS[4]).inv_anc_w
    gf4 = rbm.FastGF2m(4, dc.DEFAULT_PRIMITIVE_POLYS[4])
    s2_dg = gf4.mul(gf4.mul(9, 9), gf4.inv(5))
    s3_dg = gf4.mul(gf4.mul(s2_dg, 9), gf4.inv(5))
    s4_dg = gf4.mul(gf4.mul(s3_dg, 9), gf4.inv(5))
    r5_prefixes = [
        [0, 0, 0, 0, 0, 7], [0, 0, 0, 0, 5, 9], [0, 0, 0, 7, 3, 11], [0, 0, 5, 3, 9, 4],
        [0, 4, 0, 0, 0, 5], [0, 4, 1, 3, 9, 2], [3, 9, 0, 0, 0, 6], [3, 9, 11, 3, 9, 12],
        [5, 9, s2_dg, s3_dg, s4_dg ^ 7, 13], [5, 9, s2_dg, s3_dg ^ 3, 2, 11],
    ]
    for t_drop, seed_val, extra_prefixes in (
        (5, 705, []),
        (9, 104, r5_prefixes),
    ):
        comp_td = dc.compile_delta_log_bm(4, t_drop, emit_kmx=False, packed=True)
        assert comp_td.stats == dc.exact_delta_log_bm_stats(4, t_drop, packed=True)
        assert dc._bm_drop_r3_hist(4, iaw4, t_drop, True)
        if t_drop >= 9:
            assert dc._bm_drop_r4_hist(4, iaw4, t_drop, True)
            assert dc._bm_drop_r5_hist(4, iaw4, t_drop, True)
            assert not dc._bm_drop_r6_hist(4, iaw4, t_drop, True)
        rng_td = np.random.default_rng(seed_val)
        two_td = 2 * t_drop
        synds_td = [[0] * two_td]
        for pref in extra_prefixes:
            synds_td.append(pref + [int(x) for x in rng_td.integers(0, 16, size=two_td - len(pref))])
        for nerr in (1, 2, 3, t_drop):
            locs = rng_td.choice(15, nerr, replace=False)
            vals = rng_td.integers(1, 16, nerr)
            synds_td.append(_encode_error_syndrome(gf4, two_td, [(int(p), int(v)) for p, v in zip(locs, vals)]))
        synds_td.extend([[int(x) for x in rng_td.integers(0, 16, size=two_td)] for _ in range(16)])
        got_td, clean_td = dc.simulate_delta_log_bm_bitsliced(comp_td, synds_td)
        assert clean_td
        for s, g in zip(synds_td, got_td):
            ref, _ = rbm.rev_bm_solve_and_uncompute(gf4, s, t_drop)
            assert g == ref[1:]

    # Non-default GF(2^12) primitive poly x^12 + x^7 + x^4 + x^3 + 1 (0x1099).
    comp_alt = dc.compile_delta_log_bm(12, 1, poly=0x1099, emit_kmx=False, packed=True)
    gf_alt = rbm.FastGF2m(12, 0x1099)
    rng = np.random.default_rng(99)
    synds = [[0, 173], [0, 0]] + [[int(x) for x in rng.integers(0, 4096, size=2)] for _ in range(14)]
    got, clean = dc.simulate_delta_log_bm_bitsliced(comp_alt, synds)
    assert clean
    for s, g in zip(synds, got):
        ref, _ = rbm.rev_bm_solve_and_uncompute(gf_alt, s, 1)
        assert g == ref[1:2]


@pytest.mark.parametrize("w", [1, 2, 3, 4])
def test_unary_stepper_ascending_and_descending_exhaustive(w: int) -> None:
    """Exhaustively verify _UnaryStepper preserves addr_q and cleans all ancillas."""
    mod = 1 << w
    anc_w = max(0, w - 1)
    seqs = [list(range(mod)), list(range(mod - 1, -1, -1))]
    if mod >= 4:
        seqs.append(list(range(1, mod - 1)))
        seqs.append(list(range(mod - 2, 0, -1)))
    for seq in seqs:
        addr = cirq.LineQubit.range(w)
        out = cirq.LineQubit.range(w, w + len(seq))
        anc = cirq.LineQubit.range(w + len(seq), w + len(seq) + anc_w)
        ops: list[cirq.Operation] = []
        st = dc._UnaryStepper(ops, addr, anc)
        for i, v in enumerate(seq):
            st.xor_eq_into(v, out[i])
        st.close()
        circ = cirq.Circuit(ops)
        tot_q = w + len(seq) + anc_w
        init = np.zeros((tot_q, 1), dtype=np.uint64)
        for av in range(mod):
            for b in range(w):
                if (av >> b) & 1:
                    init[b, 0] |= np.uint64(1 << av)
        end = g12.simulate_circuit_bitsliced(circ, init)
        mask = np.uint64((1 << mod) - 1)
        assert np.array_equal(end[:w, 0] & mask, init[:w, 0] & mask)
        assert np.all((end[w + len(seq) :, 0] & mask) == 0)
        for i, v in enumerate(seq):
            for av in range(mod):
                got = int((end[w + i, 0] >> np.uint64(av)) & np.uint64(1))
                assert got == (1 if av == v else 0)


@pytest.mark.parametrize(
    "m,t,packed,reuse_bm_anc",
    [
        (4, 1, True, True),
        (4, 1, True, False),
        (4, 2, True, True),
        (4, 2, True, False),
        (4, 3, True, True),
        (4, 3, False, True),
        (6, 2, True, True),
        (8, 2, True, False),
    ],
)
def test_exact_dqi_decoder_stats_matches_compiled_gate_for_gate(
    m: int, t: int, packed: bool, reuse_bm_anc: bool
) -> None:
    """Verify exact O(n + t^2) stats formula matches compiled DQI decoder gate-for-gate."""
    comp = dc.compile_dqi_decoder(
        m, t, emit_kmx=False, packed=packed, reuse_bm_anc=reuse_bm_anc
    )
    est = dc.exact_dqi_decoder_stats(m, t, packed=packed, reuse_bm_anc=reuse_bm_anc)
    assert est == comp.stats


@pytest.mark.parametrize("reuse_bm_anc", [True, False])
@pytest.mark.parametrize("m,t", [(4, 1), (4, 2), (4, 3), (6, 2)])
def test_dqi_decoder_bitsliced_recovery_and_uncorrectable_bijectivity(
    m: int, t: int, reuse_bm_anc: bool
) -> None:
    """End-to-end RS syndromes -> (loc_out, mag_out) across 0..t errors + uncorrectable vectors."""
    import rs_decoder_cost as rs

    poly = dc.DEFAULT_PRIMITIVE_POLYS[m]
    gf = rs.GF2m(m, poly)
    n = (1 << m) - 1
    emit_kmx = m == 4 and t == 2 and reuse_bm_anc
    comp = dc.compile_dqi_decoder(m, t, poly=poly, emit_kmx=emit_kmx, reuse_bm_anc=reuse_bm_anc)
    if emit_kmx:
        assert comp.kmx_text is not None

    rng = np.random.default_rng(700 + 31 * m + t + int(reuse_bm_anc))
    synds: list[list[int]] = []
    expected_errs: list[dict[int, int]] = []
    # Valid 0..t-error RS codewords (multiple samples per weight).
    for nu in range(t + 1):
        for _ in range(4):
            err_word = [0] * n
            locs = [int(p) for p in rng.choice(n, size=nu, replace=False)]
            e_map: dict[int, int] = {}
            for pos in locs:
                mag = int(rng.integers(1, 1 << m))
                err_word[pos] = mag
                e_map[pos] = mag
            synds.append(rs.rs_syndromes(gf, err_word, 2 * t))
            expected_errs.append(e_map)

    # Arbitrary uncorrectable syndromes (strict ancilla cleanup still mandatory).
    n_valid = len(synds)
    for _ in range(12):
        synds.append([int(x) for x in rng.integers(0, 1 << m, size=2 * t)])

    loc_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    mag_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]

    got_loc, got_mag, clean = dc.simulate_dqi_decoder_bitsliced(
        comp, synds, loc_seed=loc_seed, mag_seed=mag_seed
    )
    assert clean

    xinv_to_pos = {(gf.pow(2, n - i) if i > 0 else 1): i for i in range(n)}
    for k in range(n_valid):
        locs_k = [got_loc[k][s] ^ loc_seed[k][s] for s in range(t)]
        mags_k = [got_mag[k][s] ^ mag_seed[k][s] for s in range(t)]
        recovered = {}
        nu = len(expected_errs[k])
        for s in range(nu):
            pos = xinv_to_pos[locs_k[s]]
            recovered[pos] = mags_k[s]
        for s in range(nu, t):
            assert locs_k[s] == 0
            assert mags_k[s] == 0
        assert recovered == expected_errs[k]

    if emit_kmx:
        assert comp.kmx_text is not None
        idx0 = 4 + 1  # nu=1 error case
        init_val = 0
        for s_i, val in enumerate(synds[idx0]):
            init_val |= val << (s_i * m)
        for s in range(t):
            init_val |= loc_seed[idx0][s] << ((2 * t + s) * m)
            init_val |= mag_seed[idx0][s] << ((2 * t + t + s) * m)
        out_val = kmx.simulate_reversible_kmx(comp.kmx_text, init_val)
        assert (out_val >> comp.stats.io_qubits) == 0
        for s in range(t):
            lv = (out_val >> ((2 * t + s) * m)) & ((1 << m) - 1)
            mv = (out_val >> ((2 * t + t + s) * m)) & ((1 << m) - 1)
            assert lv == got_loc[idx0][s]
            assert mv == got_mag[idx0][s]


def test_dqi_decoder_gf4096_t35_exact_counts() -> None:
    """Check official RS(4095, 4025, t=35) DQI decoder exact resource envelope."""
    assert dc._slot_selector_pool_width(35) == 68
    assert dc._slot_selector_pool_width(35, assume_cnt_lt_t=False) == 72
    st_reuse = dc.exact_dqi_decoder_stats(12, 35, packed=True, reuse_bm_anc=True)
    st_live = dc.exact_dqi_decoder_stats(12, 35, packed=True, reuse_bm_anc=False)
    assert st_reuse.io_qubits == 4 * 35 * 12  # 1,680 I/O qubits
    assert st_reuse.cf_anc_qubits <= st_reuse.bm_anc_qubits
    assert st_reuse.num_qubits == 3805  # ZERO extra qubits beyond packed BM!
    assert st_reuse.ccx_count <= 2_818_100
    assert st_reuse.cx_count <= 38_236_000
    assert st_reuse.x_count <= 305_000
    assert st_live.cx_count <= 30_100_000
    assert st_live.ccx_count < st_reuse.ccx_count
    assert st_reuse.q2_ccx < st_live.q2_ccx
    assert st_reuse.t_count == 0


def test_dqi_decoder_t1_edge_case() -> None:
    """Verify 1-hot slot cursor and Forney edge case at t=1 (0/1 error + uncorrectable)."""
    import rs_decoder_cost as rs

    m, t = 4, 1
    gf = rs.GF2m(m, dc.DEFAULT_PRIMITIVE_POLYS[m])
    n = (1 << m) - 1
    comp = dc.compile_dqi_decoder(m, t, packed=True, reuse_bm_anc=True)
    est = dc.exact_dqi_decoder_stats(m, t, packed=True, reuse_bm_anc=True)
    assert comp.stats == est

    rng = np.random.default_rng(401)
    synds = [rs.rs_syndromes(gf, [0] * n, 2)]
    ew1 = [0] * n
    ew1[7] = 11
    synds.append(rs.rs_syndromes(gf, ew1, 2))
    synds.append([9, 3])  # random 2-symbol syndrome
    loc_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    mag_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    got_loc, got_mag, clean = dc.simulate_dqi_decoder_bitsliced(
        comp, synds, loc_seed=loc_seed, mag_seed=mag_seed
    )
    assert clean
    assert (got_loc[0][0] ^ loc_seed[0][0]) == 0 and (got_mag[0][0] ^ mag_seed[0][0]) == 0
    assert (got_loc[1][0] ^ loc_seed[1][0]) == gf.pow(2, n - 7)
    assert (got_mag[1][0] ^ mag_seed[1][0]) == 11


def test_dqi_decoder_m12_tower12_end_to_end_recovery() -> None:
    """Verify Toom-3 GF(2^12) Pass-2 Horner basis parity, exact stats, and 0..3-error recovery."""
    import rs_decoder_cost as rs

    m, t = 12, 3
    poly = dc.DEFAULT_PRIMITIVE_POLYS[m]
    gf = rs.GF2m(m, poly)
    n = (1 << m) - 1
    comp = dc.compile_dqi_decoder(m, t, poly=poly, packed=True, reuse_bm_anc=True)
    est = dc.exact_dqi_decoder_stats(m, t, poly=poly, packed=True, reuse_bm_anc=True)
    assert comp.stats == est

    rng = np.random.default_rng(1203)
    synds: list[list[int]] = []
    expected_errs: list[dict[int, int]] = []
    for nu in range(t + 1):
        ew = [0] * n
        locs = [int(p) for p in rng.choice(n, size=nu, replace=False)]
        em: dict[int, int] = {}
        for pos in locs:
            mag = int(rng.integers(1, 1 << m))
            ew[pos] = mag
            em[pos] = mag
        synds.append(rs.rs_syndromes(gf, ew, 2 * t))
        expected_errs.append(em)
    for _ in range(4):
        synds.append([int(x) for x in rng.integers(0, 1 << m, size=2 * t)])

    loc_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    mag_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    got_loc, got_mag, clean = dc.simulate_dqi_decoder_bitsliced(
        comp, synds, loc_seed=loc_seed, mag_seed=mag_seed
    )
    assert clean

    xinv_to_pos = {(gf.pow(2, n - i) if i > 0 else 1): i for i in range(n)}
    for k in range(t + 1):
        lk = [got_loc[k][s] ^ loc_seed[k][s] for s in range(t)]
        mk = [got_mag[k][s] ^ mag_seed[k][s] for s in range(t)]
        got = {xinv_to_pos[lk[s]]: mk[s] for s in range(len(expected_errs[k]))}
        assert got == expected_errs[k]
        assert all(lk[s] == 0 and mk[s] == 0 for s in range(len(expected_errs[k]), t))


def test_dqi_rs4095_tight_stats_and_unpacked_roundtrip() -> None:
    """Verify exact RS(4095,4025,t=35) gate/qubit ceilings and unpacked BM roundtrip."""
    bp = dc.exact_delta_log_bm_stats(12, 35, packed=True)
    bu = dc.exact_delta_log_bm_stats(12, 35, packed=False)
    assert bp.num_qubits == 2965 and bp.ccx_count <= 1_010_254 and bp.cx_count <= 9_610_713
    assert bu.num_qubits == 3874 and bu.ccx_count <= 812_860 and bu.cx_count <= 9_780_386

    st_reuse = dc.exact_dqi_decoder_stats(12, 35, packed=True, reuse_bm_anc=True)
    st_live = dc.exact_dqi_decoder_stats(12, 35, packed=True, reuse_bm_anc=False)
    assert st_reuse.num_qubits == 3805
    assert st_reuse.ccx_count <= 2_818_006
    assert st_reuse.cx_count <= 38_235_216
    assert st_reuse.q2_ccx < 4.08e13
    assert st_live.num_qubits == 5348
    assert st_live.ccx_count <= 1_890_822
    assert st_live.cx_count <= 29_377_640
    # Verify drop_last compilation parity directly for t >= 3.
    for m_dl, t_dl in ((4, 3), (4, 4)):
        assert dc.compile_dqi_decoder(m_dl, t_dl, packed=True, reuse_bm_anc=True).stats == dc.exact_dqi_decoder_stats(
            m_dl, t_dl, packed=True, reuse_bm_anc=True
        )

    # Exhaustively verify deferred-uncompute emit_inv_clean_xor vs emit_inv_fwd across m in {4, 6, 8, 12}.
    for m_inv, exp_ccx in ((4, 12), (6, 30), (8, 66), (12, 102)):
        arith_i = dc._GFArithEmitter(m_inv, dc.DEFAULT_PRIMITIVE_POLYS[m_inv])
        qs_c = cirq.LineQubit.range(2 * m_inv + arith_i.inv_anc_w)
        qs_f = cirq.LineQubit.range(2 * m_inv + arith_i.inv_anc_w)
        c_ops: list[cirq.Operation] = []
        f_ops: list[cirq.Operation] = []
        arith_i.emit_inv_clean_xor(c_ops, qs_c[:m_inv], qs_c[m_inv : 2 * m_inv], None, qs_c[2 * m_inv :])
        arith_i.emit_inv_fwd(f_ops, qs_f[:m_inv], qs_f[m_inv : 2 * m_inv], qs_f[2 * m_inv :])
        assert dc._count_ops(c_ops)[2] == exp_ccx
        n_el = 1 << m_inv
        nw = (n_el + 63) // 64
        st_c = np.zeros((len(qs_c), nw), dtype=np.uint64)
        st_f = np.zeros((len(qs_f), nw), dtype=np.uint64)
        for idx in range(n_el):
            w_i, sh_i = idx >> 6, np.uint64(idx & 63)
            for b_i in range(m_inv):
                if (idx >> b_i) & 1:
                    st_c[b_i, w_i] |= np.uint64(1) << sh_i
                    st_f[b_i, w_i] |= np.uint64(1) << sh_i
                if ((~idx) >> b_i) & 1:
                    st_c[m_inv + b_i, w_i] |= np.uint64(1) << sh_i
                    st_f[m_inv + b_i, w_i] |= np.uint64(1) << sh_i
        out_c = dc.g12.simulate_circuit_bitsliced(cirq.Circuit(c_ops), st_c)
        out_f = dc.g12.simulate_circuit_bitsliced(cirq.Circuit(f_ops), st_f)
        assert np.array_equal(out_c[:m_inv], st_c[:m_inv])
        assert np.array_equal(out_c[m_inv : 2 * m_inv], out_f[m_inv : 2 * m_inv])
        assert np.all(out_c[2 * m_inv :] == 0)

    comp_un = dc.compile_dqi_decoder(4, 2, packed=False, reuse_bm_anc=True)
    assert comp_un.stats == dc.exact_dqi_decoder_stats(4, 2, packed=False, reuse_bm_anc=True)
    gf4 = dc.rs.GF2m(4, dc.DEFAULT_PRIMITIVE_POLYS[4])
    synds = [[0] * 4]
    expected = [{}]
    for pos, mag in ((0, 5), (4, 9)):
        ew = [0] * 15
        ew[pos] = mag
        synds.append(dc.rs.rs_syndromes(gf4, ew, 4))
        expected.append({pos: mag})
    ew2 = [0] * 15
    ew2[2] = 3
    ew2[11] = 14
    synds.append(dc.rs.rs_syndromes(gf4, ew2, 4))
    expected.append({2: 3, 11: 14})
    got_loc, got_mag, clean = dc.simulate_dqi_decoder_bitsliced(comp_un, synds)
    assert clean
    xinv_to_pos = {(gf4.pow(2, 15 - i) if i > 0 else 1): i for i in range(15)}
    for k, exp in enumerate(expected):
        got = {xinv_to_pos[got_loc[k][s]]: got_mag[k][s] for s in range(len(exp))}
        assert got == exp


def test_dqi_cond_inv_clean_and_drop_scale_inv() -> None:
    """Verify conditional clean inversion (`m in {4,6,8,12}` + zero-anc `m=12` split) & `drop_scale_inv` parity."""
    for m_inv in (4, 6, 8, 12):
        arith_i = dc._GFArithEmitter(m_inv, dc.DEFAULT_PRIMITIVE_POLYS[m_inv])
        k_half = m_inv // 2
        qs = cirq.LineQubit.range(2 * m_inv + arith_i.inv_anc_w + 1 + k_half)
        cond_q = qs[2 * m_inv + arith_i.inv_anc_w]
        c_ops: list[cirq.Operation] = []
        arith_i.emit_cond_inv_clean_xor(
            c_ops, cond_q, qs[:m_inv], qs[m_inv : 2 * m_inv],
            qs[2 * m_inv : 2 * m_inv + arith_i.inv_anc_w],
            qs[2 * m_inv + arith_i.inv_anc_w + 1 :],
        )
        f_ops: list[cirq.Operation] = []
        arith_i.emit_inv_fwd(
            f_ops, qs[:m_inv], qs[m_inv : 2 * m_inv], qs[2 * m_inv : 2 * m_inv + arith_i.inv_anc_w]
        )
        n_el = 1 << m_inv
        nw = (n_el + 63) // 64
        for cond_val in (0, 1):
            st_c = np.zeros((len(qs), nw), dtype=np.uint64)
            st_f = np.zeros((2 * m_inv + arith_i.inv_anc_w, nw), dtype=np.uint64)
            for idx in range(n_el):
                w_i, sh_i = idx >> 6, np.uint64(idx & 63)
                for b_i in range(m_inv):
                    if (idx >> b_i) & 1:
                        st_c[b_i, w_i] |= np.uint64(1) << sh_i
                        st_f[b_i, w_i] |= np.uint64(1) << sh_i
                    if ((~idx) >> b_i) & 1:
                        st_c[m_inv + b_i, w_i] |= np.uint64(1) << sh_i
                        if cond_val:
                            st_f[m_inv + b_i, w_i] |= np.uint64(1) << sh_i
                if cond_val:
                    st_c[2 * m_inv + arith_i.inv_anc_w, w_i] |= np.uint64(1) << sh_i
            out_c = dc.g12.simulate_circuit_bitsliced(cirq.Circuit(c_ops), st_c)
            assert np.array_equal(out_c[:m_inv], st_c[:m_inv])
            assert np.all(out_c[2 * m_inv : 2 * m_inv + arith_i.inv_anc_w] == 0)
            assert np.all(out_c[2 * m_inv + arith_i.inv_anc_w + 1 :] == 0)
            if cond_val:
                out_f = dc.g12.simulate_circuit_bitsliced(cirq.Circuit(f_ops), st_f)
                assert np.array_equal(out_c[m_inv : 2 * m_inv], out_f[m_inv : 2 * m_inv])
            else:
                assert np.array_equal(out_c[m_inv : 2 * m_inv], st_c[m_inv : 2 * m_inv])

        if m_inv == 12:
            s_ops: list[cirq.Operation] = []
            arith_i.emit_cond_inv_clean_split_xor(
                s_ops, cond_q, qs[:12], qs[12:24], qs[24 : 24 + arith_i.inv_anc_w]
            )
            for cond_val in (0, 1):
                st_s = np.zeros((24 + arith_i.inv_anc_w + 1, nw), dtype=np.uint64)
                st_f = np.zeros((24 + arith_i.inv_anc_w, nw), dtype=np.uint64)
                for idx in range(n_el):
                    w_i, sh_i = idx >> 6, np.uint64(idx & 63)
                    for b_i in range(12):
                        if (idx >> b_i) & 1:
                            st_s[b_i, w_i] |= np.uint64(1) << sh_i
                            st_f[b_i, w_i] |= np.uint64(1) << sh_i
                        if ((~idx) >> b_i) & 1:
                            st_s[12 + b_i, w_i] |= np.uint64(1) << sh_i
                            if cond_val:
                                st_f[12 + b_i, w_i] |= np.uint64(1) << sh_i
                    if cond_val:
                        st_s[24 + arith_i.inv_anc_w, w_i] |= np.uint64(1) << sh_i
                out_s = dc.g12.simulate_circuit_bitsliced(cirq.Circuit(s_ops), st_s)
                assert np.array_equal(out_s[:12], st_s[:12])
                assert np.all(out_s[24 : 24 + arith_i.inv_anc_w] == 0)
                if cond_val:
                    out_f = dc.g12.simulate_circuit_bitsliced(cirq.Circuit(f_ops), st_f)
                    assert np.array_equal(out_s[12:24], out_f[12:24])
                else:
                    assert np.array_equal(out_s[12:24], st_s[12:24])

    assert dc._bm_drop_scale_inv(12, dc.INV_ANC_WIDTH[12], 10, True)
    assert dc._bm_drop_scale_inv(6, dc.INV_ANC_WIDTH[6], 3, True)
    assert not dc._bm_drop_scale_inv(12, dc.INV_ANC_WIDTH[12], 5, True)
    assert not dc._bm_drop_scale_inv(4, dc.INV_ANC_WIDTH[4], 2, True)
    for m_p, t_p in ((4, 3), (6, 3), (12, 5)):
        comp_p = dc.compile_dqi_decoder(m_p, t_p, packed=True, reuse_bm_anc=True)
        assert comp_p.stats == dc.exact_dqi_decoder_stats(m_p, t_p, packed=True, reuse_bm_anc=True)


def test_bm_drop_r6_all_23_states_and_dqi_6_16() -> None:
    """Verify `drop_r6` across all 23 reachable `(f0..f6)` BM states & end-to-end `DQI(6, 16)` parity."""
    for m_chk, t_chk, expected in ((4, 9, False), (4, 16, True), (6, 16, True), (12, 35, True)):
        assert dc._bm_drop_r6_hist(m_chk, dc.INV_ANC_WIDTH[m_chk], t_chk, True) is expected
    assert not dc._bm_drop_r6_hist(12, dc.INV_ANC_WIDTH[12], 35, False)

    gf4 = rbm.FastGF2m(4, dc.DEFAULT_PRIMITIVE_POLYS[4])
    rng = np.random.default_rng(606)
    seen_flags: dict[tuple[int, ...], list[int]] = {}
    true_bm_cases: list[list[int]] = []

    def _walk(
        r: int,
        l_cur: int,
        sig: list[int],
        b_poly: list[int],
        pref: list[int],
        flags: tuple[int, ...],
        saw_upd: bool,
    ) -> None:
        if r == 7:
            if flags not in seen_flags:
                seen_flags[flags] = pref
            if saw_upd and len(true_bm_cases) < 6:
                true_bm_cases.append(pref)
            return
        base_d = 0
        for j in range(1, l_cur + 1):
            if sig[j] and pref[r - j]:
                base_d ^= gf4.mul(sig[j], pref[r - j])
        b_shift = [0] + b_poly[:7]
        # Branch 1: d == 0 -> fl = 0, sig unchanged, b_poly shifted.
        _walk(r + 1, l_cur, sig, b_shift, pref + [base_d], flags + (0,), saw_upd)
        # Branch 2: d != 0 (either BM jump when 2L <= r or true-BM non-jump update when 2L > r).
        d_nz = 1 + ((r * 5 + l_cur * 3 + len(seen_flags)) % 15)
        sr = base_d ^ d_nz
        new_sig = [sig[i] ^ gf4.mul(d_nz, b_shift[i]) for i in range(8)]
        if 2 * l_cur <= r:
            inv_d = gf4.inv(d_nz)
            new_b = [gf4.mul(sig[i], inv_d) for i in range(8)]
            _walk(r + 1, r + 1 - l_cur, new_sig, new_b, pref + [sr], flags + (1,), saw_upd)
        else:
            _walk(r + 1, l_cur, new_sig, b_shift, pref + [sr], flags + (0,), True)

    _walk(0, 0, [1] + [0] * 7, [1] + [0] * 7, [], (), False)
    assert len(seen_flags) == 23 and len(true_bm_cases) >= 4

    comp_bm = dc.compile_delta_log_bm(4, 16, emit_kmx=False, packed=True)
    assert comp_bm.stats == dc.exact_delta_log_bm_stats(4, 16, packed=True)
    prefs_bm = list(seen_flags.values()) + true_bm_cases
    synds_bm = [pref + [int(x) for x in rng.integers(0, 16, size=25)] for pref in prefs_bm]
    got_bm, clean_bm = dc.simulate_delta_log_bm_bitsliced(comp_bm, synds_bm)
    assert clean_bm
    for s, g in zip(synds_bm, got_bm):
        ref, _ = rbm.rev_bm_solve_and_uncompute(gf4, s, 16)
        assert g == ref[1:]

    # Also test exact stats + bitsliced E2E decode with `drop_r6` active at m=6, t=16.
    comp6 = dc.compile_dqi_decoder(6, 16, packed=True, reuse_bm_anc=True)
    assert comp6.stats == dc.exact_dqi_decoder_stats(6, 16, packed=True, reuse_bm_anc=True)
    gf6 = dc.rs.GF2m(6, dc.DEFAULT_PRIMITIVE_POLYS[6])
    n6 = (1 << 6) - 1
    ew0 = [0] * n6
    ew1 = [0] * n6
    ew1[13] = 27
    ew16 = [0] * n6
    for idx_e, pos_e in enumerate(rng.choice(n6, 16, replace=False)):
        ew16[int(pos_e)] = int(rng.integers(1, 64))
    synds6 = [
        dc.rs.rs_syndromes(gf6, ew0, 32),
        dc.rs.rs_syndromes(gf6, ew1, 32),
        dc.rs.rs_syndromes(gf6, ew16, 32),
        [int(x) for x in rng.integers(0, 64, size=32)],
    ]
    loc_seed = [[int(x) for x in rng.integers(0, 64, size=16)] for _ in synds6]
    mag_seed = [[int(x) for x in rng.integers(0, 64, size=16)] for _ in synds6]
    got_loc, got_mag, clean6 = dc.simulate_dqi_decoder_bitsliced(
        comp6, synds6, loc_seed=loc_seed, mag_seed=mag_seed
    )
    assert clean6
    xinv6 = {(gf6.pow(2, n6 - i) if i > 0 else 1): i for i in range(n6)}
    for k, ew_ref in enumerate((ew0, ew1, ew16)):
        exp_map = {pos: val for pos, val in enumerate(ew_ref) if val != 0}
        rec = {}
        for s in range(16):
            lv = got_loc[k][s] ^ loc_seed[k][s]
            mv = got_mag[k][s] ^ mag_seed[k][s]
            if lv != 0:
                rec[xinv6[lv]] = mv
        assert rec == exp_map


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("m,t", [(4, 2), (4, 3), (6, 3)])
def test_dqi_bounded_deg_t_parity_and_bm_toggle(m: int, t: int, packed: bool) -> None:
    """Verify Step-1 k<=min(r,t) matches full BM on 0..t errors and cleans all uncorrectable inputs."""
    gf = dc.rs.GF2m(m, dc.DEFAULT_PRIMITIVE_POLYS[m])
    n = (1 << m) - 1
    c_true = dc.compile_dqi_decoder(m, t, packed=packed, reuse_bm_anc=True, bounded_deg_t=True)
    c_false = dc.compile_dqi_decoder(m, t, packed=packed, reuse_bm_anc=True, bounded_deg_t=False)
    assert c_true.stats == dc.exact_dqi_decoder_stats(
        m, t, packed=packed, reuse_bm_anc=True, bounded_deg_t=True
    )
    assert c_false.stats == dc.exact_dqi_decoder_stats(
        m, t, packed=packed, reuse_bm_anc=True, bounded_deg_t=False
    )
    assert c_true.stats.ccx_count < c_false.stats.ccx_count

    bm_true = dc.compile_delta_log_bm(m, t, emit_kmx=False, packed=packed, bounded_deg_t=True)
    assert bm_true.stats == dc.exact_delta_log_bm_stats(
        m, t, packed=packed, bounded_deg_t=True
    )
    assert bm_true.stats.ccx_count < dc.exact_delta_log_bm_stats(
        m, t, packed=packed, bounded_deg_t=False
    ).ccx_count

    rng = np.random.default_rng(1280 + 17 * m + t + int(packed))
    synds = [dc.rs.rs_syndromes(gf, [0] * n, 2 * t)]
    for wt in range(1, t + 1):
        for _ in range(3):
            ew = [0] * n
            for pos in rng.choice(n, size=wt, replace=False):
                ew[int(pos)] = int(rng.integers(1, 1 << m))
            synds.append(dc.rs.rs_syndromes(gf, ew, 2 * t))
    n_valid = len(synds)
    for _ in range(24):
        synds.append([int(x) for x in rng.integers(0, 1 << m, size=2 * t)])

    loc_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    mag_seed = [[int(x) for x in rng.integers(0, 1 << m, size=t)] for _ in synds]
    lt, mt, ct = dc.simulate_dqi_decoder_bitsliced(c_true, synds, loc_seed=loc_seed, mag_seed=mag_seed)
    lf, mf, cf = dc.simulate_dqi_decoder_bitsliced(c_false, synds, loc_seed=loc_seed, mag_seed=mag_seed)
    assert ct and cf
    assert lt[:n_valid] == lf[:n_valid]
    assert mt[:n_valid] == mf[:n_valid]






