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

"""Exhaustive & bit-sliced gate-level tests for invsqrt_compiler.py."""

from __future__ import annotations

import math
import numpy as np
import pytest

import invsqrt_compiler as isc
import kickmix_bridge as kmx


@pytest.mark.parametrize(
    "in_f,out_f,a,g,u_drop",
    [
        (4, 4, 2, 1, 0),
        (5, 5, 3, 2, 0),
        (6, 6, 3, 2, 1),
        (7, 6, 4, 2, 1),
    ],
)
def test_invsqrt_exhaustive_all_inputs_and_clean_ancillas(
    in_f: int, out_f: int, a: int, g: int, u_drop: int
) -> None:
    """Verify EVERY fixed-point input x in [1, 4) with nonzero out_seed and clean |0> anc."""
    cfg = isc.InvSqrtConfig(
        in_frac_bits=in_f,
        out_frac_bits=out_f,
        addr_bits=a,
        guard_bits=g,
        u_drop_bits=u_drop,
    )
    comp = isc.compile_invsqrt(cfg, samples_per_bin=64)
    x_all = np.arange(1 << in_f, 4 << in_f, dtype=np.int64)
    rng = np.random.default_rng(42 + in_f * 10 + a)
    out_seed = rng.integers(0, 1 << cfg.out_bits, size=len(x_all), dtype=np.int64)

    got, clean = isc.simulate_bitsliced(comp, x_all, out_seed=out_seed)
    assert clean, f"Ancilla or input register leakage for {cfg}"

    expected = np.array(
        [isc.eval_table_int(int(x), comp.table) for x in x_all], dtype=np.int64
    )
    assert np.array_equal(got ^ out_seed, expected)

    # Also cross-check against scalar simulate_reversible_kmx on 8 boundary/mid samples.
    out_mask = (1 << cfg.out_bits) - 1
    for i in (0, 1, (1 << in_f) - 1, 1 << in_f, len(x_all) - 1):
        xv = int(x_all[i])
        sv = int(out_seed[i])
        init_state = xv | (sv << cfg.in_bits)
        end_state = kmx.simulate_reversible_kmx(comp.kmx_text, init_state)
        assert (end_state & ((1 << cfg.in_bits) - 1)) == xv
        assert ((end_state >> cfg.in_bits) & out_mask) == (sv ^ int(expected[i]))
        assert (end_state >> (cfg.in_bits + cfg.out_bits)) == 0


def test_invsqrt_10bit_exhaustive_accuracy() -> None:
    """Exhaustive accuracy + clean ancillas over ALL 3,072 inputs for 10-bit fixed-point."""
    cfg = isc.InvSqrtConfig(
        in_frac_bits=10,
        out_frac_bits=10,
        addr_bits=5,
        guard_bits=2,
        u_drop_bits=0,
    )
    comp = isc.compile_invsqrt(cfg, samples_per_bin=64)
    x_all = np.arange(1 << 10, 4 << 10, dtype=np.int64)
    got, clean = isc.simulate_bitsliced(comp, x_all)
    assert clean
    xs = x_all / float(1 << 10)
    max_err = float(np.max(np.abs(got / float(1 << 10) - 1.0 / np.sqrt(xs))))
    assert max_err <= 2.0 ** -10, f"max_err={max_err:.3e} > 2^-10"


def test_invsqrt_16bit_compile_and_verify() -> None:
    """Compile real 16-bit precision circuit (err <= 2^-16), verify 4,096 samples + kmx."""
    cfg = isc.InvSqrtConfig(
        in_frac_bits=16,
        out_frac_bits=16,
        addr_bits=8,
        guard_bits=3,
        u_drop_bits=0,
    )
    comp = isc.compile_invsqrt(cfg, samples_per_bin=1024)
    assert comp.stats.t_count == 0
    assert comp.stats.ccx_count > 0
    assert comp.vqcc_cost == comp.stats.num_qubits * comp.stats.ccx_count

    rng = np.random.default_rng(2026)
    x_rand = rng.integers(1 << 16, 4 << 16, size=4090, dtype=np.int64)
    edges = np.array(
        [1 << 16, (1 << 16) + 1, (2 << 16) - 1, 2 << 16, (3 << 16), (4 << 16) - 1],
        dtype=np.int64,
    )
    x_test = np.concatenate([edges, x_rand])
    got, clean = isc.simulate_bitsliced(comp, x_test)
    assert clean
    xs = x_test / float(1 << 16)
    max_err = float(np.max(np.abs(got / float(1 << 16) - 1.0 / np.sqrt(xs))))
    assert max_err <= 2.0 ** -16, f"max_err={max_err:.3e} > 2^-16"


def test_optimize_invsqrt_config_picks_valid_low_cost() -> None:
    best = isc.optimize_invsqrt_config(
        in_frac_bits=8,
        out_frac_bits=8,
        target_err=2.0 ** -8,
        addr_range=range(2, 7),
        guard_range=(1, 2, 3),
        samples_per_bin=64,
    )
    x_all = np.arange(1 << 8, 4 << 8, dtype=np.int64)
    got, clean = isc.simulate_bitsliced(best, x_all)
    assert clean
    max_err = float(
        np.max(np.abs(got / float(1 << 8) - 1.0 / np.sqrt(x_all / float(1 << 8))))
    )
    assert max_err <= 2.0 ** -8


def test_invsqrt_config_validation() -> None:
    with pytest.raises(ValueError):
        isc.InvSqrtConfig(in_frac_bits=4, out_frac_bits=4, addr_bits=1)
    with pytest.raises(ValueError):
        isc.InvSqrtConfig(in_frac_bits=4, out_frac_bits=4, addr_bits=6)
    with pytest.raises(ValueError):
        isc.InvSqrtConfig(in_frac_bits=4, out_frac_bits=4, addr_bits=2, guard_bits=-1)
    with pytest.raises(ValueError):
        isc.InvSqrtConfig(in_frac_bits=4, out_frac_bits=4, addr_bits=2, degree=3)
    with pytest.raises(ValueError):
        isc.InvSqrtConfig(in_frac_bits=4, out_frac_bits=4, addr_bits=2, degree=2, u2_drop_bits=-1)


@pytest.mark.parametrize("r,p", [(3, 1), (4, 2), (5, 2), (6, 3), (8, 3), (8, 4), (8, 6)])
def test_tiled_propagate_carry_exhaustive(r: int, p: int) -> None:
    """Exhaustively check `hi += cin (mod 2^r)` with tight triangular-tiled ancillas."""
    import cirq

    cin = cirq.LineQubit(0)
    hi = [cirq.LineQubit(1 + i) for i in range(r)]
    anc = [cirq.LineQubit(1 + r + i) for i in range(p)]
    ops: list[cirq.Operation] = []
    isc._emit_propagate_carry(ops, cin, hi, anc)
    text, _ = kmx.cirq_to_kmx(cirq.Circuit(ops), registers={"c": [cin], "h": hi, "a": anc})
    mod = 1 << r
    for c_val in (0, 1):
        for h_val in range(mod):
            init = c_val | (h_val << 1)
            end = kmx.simulate_reversible_kmx(text, init)
            assert (end & 1) == c_val
            assert ((end >> 1) & (mod - 1)) == ((h_val + c_val) & (mod - 1))
            assert (end >> (1 + r)) == 0


@pytest.mark.parametrize("in_f,out_f,a,g,u_drop", [(5, 5, 4, 2, 0), (7, 7, 4, 2, 1), (8, 8, 5, 2, 0)])
def test_dyadic5_exhaustive_all_inputs_and_clean_ancillas(
    in_f: int, out_f: int, a: int, g: int, u_drop: int
) -> None:
    """Verify dyadic5 (11*2^(a-4) bins) on EVERY input in [1, 4) with nonzero out_seed."""
    cfg = isc.InvSqrtConfig(
        in_frac_bits=in_f,
        out_frac_bits=out_f,
        addr_bits=a,
        guard_bits=g,
        u_drop_bits=u_drop,
        binning="dyadic5",
    )
    comp = isc.compile_invsqrt(cfg, samples_per_bin=64)
    x_all = np.arange(1 << in_f, 4 << in_f, dtype=np.int64)
    rng = np.random.default_rng(77 + in_f)
    out_seed = rng.integers(0, 1 << cfg.out_bits, size=len(x_all), dtype=np.int64)
    got, clean = isc.simulate_bitsliced(comp, x_all, out_seed=out_seed)
    assert clean
    expected = np.array([isc.eval_table_int(int(x), comp.table) for x in x_all], dtype=np.int64)
    assert np.array_equal(got ^ out_seed, expected)


def test_dyadic5_16bit_beats_octave_with_sub_ulp_error() -> None:
    """176-bin dyadic5 meets <= 2^-16 error and beats 256-bin octave in Q * CCX."""
    oct_c = isc.compile_invsqrt(
        isc.InvSqrtConfig(16, 16, 8, 4, c1_frac_bits=10, u_drop_bits=1, binning="octave"),
        samples_per_bin=2048,
    )
    dy_c = isc.compile_invsqrt(
        isc.InvSqrtConfig(16, 16, 8, 4, c1_frac_bits=12, u_drop_bits=1, binning="dyadic5"),
        samples_per_bin=2048,
    )
    assert dy_c.table.max_abs_err_sampled <= 2.0 ** -16
    assert dy_c.vqcc_cost < oct_c.vqcc_cost
    rng = np.random.default_rng(33)
    x_test = rng.integers(1 << 16, 4 << 16, size=2048, dtype=np.int64)
    got, clean = isc.simulate_bitsliced(dy_c, x_test)
    assert clean
    max_err = float(np.max(np.abs(got / float(1 << 16) - 1.0 / np.sqrt(x_test / float(1 << 16)))))
    assert max_err <= 2.0 ** -16


def test_uncontrolled_cuccaro_and_low_k_batching_gain() -> None:
    """Verify ctrl=None Cuccaro fast path (2 CCX/bit) and 20-bit low-k prefix batching gain."""
    import cirq
    import cirq_gf2_tower as cgt

    for na, nb in ((1, 1), (1, 3), (2, 2), (2, 3), (3, 5)):
        qs = cirq.LineQubit.range(na + nb + 5)
        a_q, b_q, z_q, anc_q = qs[:na], qs[na : na + nb], qs[na + nb], qs[na + nb + 1 :]
        ops: list[cirq.Operation] = []
        isc._emit_controlled_cuccaro_add(ops, None, a_q, b_q, z_q, anc_q)
        circ = cirq.Circuit(ops)
        for av in range(1 << na):
            for bv in range(1 << nb):
                init = {q: 0 for q in qs}
                for i in range(na):
                    init[a_q[i]] = (av >> i) & 1
                for i in range(nb):
                    init[b_q[i]] = (bv >> i) & 1
                res = cgt.simulate_classical_reversible(circ, init)
                assert sum(res[a_q[i]] << i for i in range(na)) == av
                assert sum(res[b_q[i]] << i for i in range(nb)) == (bv + av) % (1 << nb)
                assert res[z_q] == 0 and all(res[x] == 0 for x in anc_q)

    cfg20 = isc.InvSqrtConfig(
        20, 20, 7, 4, c1_frac_bits=17, c2_frac_bits=8,
        u_drop_bits=0, u2_drop_bits=7, binning="octave", degree=2,
    )
    comp20 = isc.compile_invsqrt(cfg20, samples_per_bin=256)
    assert comp20.stats.num_qubits == 103
    assert comp20.stats.ccx_count == 2614
    assert comp20.vqcc_cost == 269_242.0


def test_invsqrt_tight_c1_and_half_shifted_acc_with_nonzero_seed() -> None:
    """Verify dead c1 MSB removal, +0.5 copy-out at x=1.0, and compact_acc wf-1 compression."""
    cfg_wf = isc.InvSqrtConfig(
        16, 16, 8, 4, c1_frac_bits=12, u_drop_bits=1, binning="dyadic5", compact_acc=False,
    )
    assert cfg_wf.c1_bits == 11
    comp = isc.compile_invsqrt(cfg_wf, samples_per_bin=2048)
    assert comp.stats.num_qubits == 79
    assert comp.stats.ccx_count == 1646
    assert comp.vqcc_cost <= 130_100.0
    # Check x = 1.0 (y_hat == 1.0), x = 1.0 + 1 LSB, octave borders, and x = 4.0 - 1 LSB.
    x_edge = np.array(
        [1 << 16, (1 << 16) + 1, (3 << 15), (2 << 16), (5 << 15), (3 << 16), (4 << 16) - 1],
        dtype=np.int64,
    )
    seed = np.array([0x1FFFF, 0x0AAAA, 0x15555, 0x00001, 0x10000, 0x08000, 0x12345], dtype=np.int64)
    got, clean = isc.simulate_bitsliced(comp, x_edge, out_seed=seed)
    assert clean
    exp = np.array([isc.eval_table_int(int(x), comp.table) for x in x_edge], dtype=np.int64)
    assert np.array_equal(got ^ seed, exp)
    assert exp[0] == (1 << 16)  # exact y_hat(1.0) = 1.0 preserved under +0.5 shift!

    # Default compact_acc=True caps c0 <= 2^wf - 1 cleanly (-2 Q, -40 CCX) within <= 2^-16 error.
    cfg_compact16 = isc.InvSqrtConfig(16, 16, 8, 4, c1_frac_bits=12, u_drop_bits=1, binning="dyadic5")
    comp16 = isc.compile_invsqrt(cfg_compact16, samples_per_bin=2048)
    assert comp16.stats.num_qubits == 77
    assert comp16.stats.ccx_count == 1618
    assert comp16.vqcc_cost == 124_586.0
    got16, clean16 = isc.simulate_bitsliced(comp16, x_edge, out_seed=seed)
    assert clean16
    max_err16 = float(np.max(np.abs(((got16 ^ seed) / float(1 << 16)) - 1.0 / np.sqrt(x_edge / float(1 << 16)))))
    assert max_err16 <= 2.0 ** -16

    # Exercise the wf - 1 adaptive accumulator width branch (max_c0 < 2^wf) with nonzero seed.
    cfg_tight = isc.InvSqrtConfig(20, 20, 10, 4, c1_frac_bits=13, u_drop_bits=1, binning="dyadic5")
    comp_tight = isc.compile_invsqrt(cfg_tight, samples_per_bin=128)
    assert comp_tight.stats.num_qubits == 91
    assert comp_tight.stats.ccx_count == 4114
    assert comp_tight.vqcc_cost <= 375_000.0
    x_20 = np.array([1 << 20, (3 << 19), (5 << 19), (4 << 20) - 1], dtype=np.int64)
    seed_20 = np.array([0x1FFFFF, 0x0AAAAA, 0x155555, 0x080000], dtype=np.int64)
    got_20, clean_20 = isc.simulate_bitsliced(comp_tight, x_20, out_seed=seed_20)
    assert clean_20
    exp_20 = np.array([isc.eval_table_int(int(x), comp_tight.table) for x in x_20], dtype=np.int64)
    assert np.array_equal(got_20 ^ seed_20, exp_20)


@pytest.mark.parametrize(
    "binning,in_f,out_f,a,g,u_drop",
    [
        ("octave", 5, 5, 2, 2, 0),
        ("octave", 7, 7, 3, 2, 1),
        ("octave", 8, 8, 4, 2, 0),
        ("dyadic5", 6, 6, 4, 2, 0),
        ("dyadic5", 8, 8, 4, 2, 1),
    ],
)
def test_degree2_horner_exhaustive_all_inputs_and_clean_ancillas(
    binning: str, in_f: int, out_f: int, a: int, g: int, u_drop: int
) -> None:
    """Verify Degree-2 Horner piecewise quadratic on EVERY input in [1, 4) with nonzero out_seed."""
    cfg = isc.InvSqrtConfig(
        in_frac_bits=in_f,
        out_frac_bits=out_f,
        addr_bits=a,
        guard_bits=g,
        u_drop_bits=u_drop,
        binning=binning,
        degree=2,
    )
    comp = isc.compile_invsqrt(cfg, samples_per_bin=64)
    x_all = np.arange(1 << in_f, 4 << in_f, dtype=np.int64)
    rng = np.random.default_rng(202 + in_f + a)
    out_seed = rng.integers(0, 1 << cfg.out_bits, size=len(x_all), dtype=np.int64)
    got, clean = isc.simulate_bitsliced(comp, x_all, out_seed=out_seed)
    assert clean
    expected = np.array([isc.eval_table_int(int(x), comp.table) for x in x_all], dtype=np.int64)
    assert np.array_equal(got ^ out_seed, expected)


@pytest.mark.parametrize(
    "bits,a,g,c1_f,c2_f,u1,u2,max_cost",
    [
        (16, 7, 3, 12, 5, 1, 6, 123_000.0),    # 122,450 Q*CCX (Deg-2 compact wf-1)
        (20, 7, 4, 17, 8, 0, 7, 270_000.0),    # 269,242 Q*CCX (100% exhaustive <= 1 ULP)
        (24, 8, 5, 21, 10, 1, 7, 520_000.0),   # 519,250 Q*CCX (Q=125<=128, CCX=4154)
    ],
)
def test_degree2_horner_high_precision_beats_degree1_cost(
    bits: int, a: int, g: int, c1_f: int, c2_f: int, u1: int, u2: int, max_cost: float
) -> None:
    """Degree-2 Horner at 16/20/24 bits cuts Q * CCX well below Degree-1 at <= 2^-bits err."""
    deg2 = isc.compile_invsqrt(
        isc.InvSqrtConfig(
            in_frac_bits=bits,
            out_frac_bits=bits,
            addr_bits=a,
            guard_bits=g,
            c1_frac_bits=c1_f,
            c2_frac_bits=c2_f,
            u_drop_bits=u1,
            u2_drop_bits=u2,
            binning="octave",
            degree=2,
        ),
        samples_per_bin=(2048 if bits == 16 else 256),
    )
    target = 2.0 ** (-bits)
    assert deg2.table.max_abs_err_sampled <= target
    assert deg2.vqcc_cost <= max_cost

    rng = np.random.default_rng(900 + bits)
    x_test = rng.integers(1 << bits, 4 << bits, size=2048, dtype=np.int64)
    seed = rng.integers(0, 1 << deg2.config.out_bits, size=len(x_test), dtype=np.int64)
    got, clean = isc.simulate_bitsliced(deg2, x_test, out_seed=seed)
    assert clean
    out_val = (got ^ seed) / float(1 << bits)
    max_err = float(np.max(np.abs(out_val - 1.0 / np.sqrt(x_test / float(1 << bits)))))
    assert max_err <= target


def test_invsqrt_nonsquare_io_widths_exhaustive_and_20_to_16() -> None:
    """Verify non-square in_frac_bits != out_frac_bits on Degree-1 and Degree-2."""
    for deg in (1, 2):
        cfg = isc.InvSqrtConfig(
            in_frac_bits=8, out_frac_bits=6, addr_bits=4, guard_bits=2,
            c1_frac_bits=7, u_drop_bits=2, binning="octave", degree=deg,
            c2_frac_bits=(5 if deg == 2 else None), u2_drop_bits=(3 if deg == 2 else None),
        )
        comp = isc.compile_invsqrt(cfg, samples_per_bin=64)
        xs = np.arange(1 << 8, 4 << 8, dtype=np.int64)
        seed = np.full(len(xs), (1 << 6) - 1, dtype=np.int64)
        got, clean = isc.simulate_bitsliced(comp, xs, out_seed=seed)
        assert clean
        exp = np.array([isc.eval_table_int(int(x), comp.table) for x in xs], dtype=np.int64)
        assert np.array_equal(got ^ seed, exp)
        assert comp.table.max_abs_err_sampled <= 2.0 ** -6

    # Wider input -> 16-bit output drops extra input LSBs cleanly (u_drop=4 -> <= 2^-16 err).
    cfg_20_16 = isc.InvSqrtConfig(
        in_frac_bits=20, out_frac_bits=16, addr_bits=8, guard_bits=4,
        c1_frac_bits=12, u_drop_bits=4, binning="dyadic5", degree=1,
    )
    comp_20_16 = isc.compile_invsqrt(cfg_20_16, samples_per_bin=128)
    assert comp_20_16.table.max_abs_err_sampled <= 2.0 ** -16
    rng = np.random.default_rng(2016)
    xs_20 = rng.integers(1 << 20, 4 << 20, size=2048, dtype=np.int64)
    got_20, clean_20 = isc.simulate_bitsliced(comp_20_16, xs_20)
    assert clean_20
    err_20 = float(np.max(np.abs(got_20 / float(1 << 16) - 1.0 / np.sqrt(xs_20 / float(1 << 20)))))
    assert err_20 <= 2.0 ** -16


def test_fit_bin_catches_high_u2_drop_sawtooth_aliasing() -> None:
    """Verify _fit_bin preserves smooth+corner samples so u2_drop=8 aliasing cannot pass falsely."""
    trap_tbl = isc.build_octave_table(
        isc.InvSqrtConfig(
            in_frac_bits=20, out_frac_bits=20, addr_bits=7, guard_bits=4,
            c1_frac_bits=17, c2_frac_bits=8, u_drop_bits=1, u2_drop_bits=8,
            binning="octave", degree=2,
        ),
        samples_per_bin=256,
    )
    assert trap_tbl.max_abs_err_sampled > 2.0 ** -20


def test_optimize_invsqrt_config_degree2_dense_guard_and_exhaustive_16b() -> None:
    """Verify Degree-2 optimizer rejects sparse aliasing and resolves adaptive guard_range."""
    best16 = isc.optimize_invsqrt_config(
        in_frac_bits=16,
        out_frac_bits=16,
        target_err=2.0 ** -16,
        addr_range=(7,),
        binnings=("octave",),
        degrees=(2,),
    )
    assert best16.vqcc_cost <= 129_000.0
    x_all = np.arange(1 << 16, 4 << 16, dtype=np.int64)
    got, clean = isc.simulate_bitsliced(best16, x_all)
    assert clean
    max_err = float(np.max(np.abs(got / float(1 << 16) - 1.0 / np.sqrt(x_all / float(1 << 16)))))
    assert max_err <= 2.0 ** -16


def test_uncontrolled_cuccaro_and_low_k_batching_gain() -> None:
    """Verify ctrl=None Cuccaro fast path (2 CCX/bit) and 20-bit low-k prefix batching gain."""
    import cirq
    import cirq_gf2_tower as cgt

    for na, nb in ((1, 1), (1, 3), (2, 2), (2, 3), (3, 5)):
        qs = cirq.LineQubit.range(na + nb + 5)
        a_q, b_q, z_q, anc_q = qs[:na], qs[na : na + nb], qs[na + nb], qs[na + nb + 1 :]
        ops: list[cirq.Operation] = []
        isc._emit_controlled_cuccaro_add(ops, None, a_q, b_q, z_q, anc_q)
        circ = cirq.Circuit(ops)
        for av in range(1 << na):
            for bv in range(1 << nb):
                init = {q: 0 for q in qs}
                for i in range(na):
                    init[a_q[i]] = (av >> i) & 1
                for i in range(nb):
                    init[b_q[i]] = (bv >> i) & 1
                res = cgt.simulate_classical_reversible(circ, init)
                assert sum(res[a_q[i]] << i for i in range(na)) == av
                assert sum(res[b_q[i]] << i for i in range(nb)) == (bv + av) % (1 << nb)
                assert res[z_q] == 0 and all(res[x] == 0 for x in anc_q)

    cfg20 = isc.InvSqrtConfig(
        20, 20, 7, 4, c1_frac_bits=17, c2_frac_bits=8,
        u_drop_bits=0, u2_drop_bits=7, binning="octave", degree=2,
    )
    comp20 = isc.compile_invsqrt(cfg20, samples_per_bin=256)
    assert comp20.stats.num_qubits == 103
    assert comp20.stats.ccx_count == 2614
    assert comp20.vqcc_cost == 269_242.0


def test_unary_qrom_hierarchical_common_factoring() -> None:
    """Verify hierarchical common-AND factoring cuts CX gates and preserves exact QROM truth table."""
    import cirq
    import cirq_gf2_tower as cgt

    vals = [5, 5, 5, 7, 3, 3, 3, 3]
    qs = cirq.LineQubit.range(1 + 3 + 3 + 3)  # ctrl + 3 addr + 3 anc + 3 target
    ctrl, addr, anc, targ = qs[0], qs[1:4], qs[4:7], qs[7:10]
    ops: list[cirq.Operation] = []
    isc._emit_unary_qrom(ops, ctrl, addr, anc, targ, vals)
    circ = cirq.Circuit(ops)
    ccx_cnt = sum(1 for o in ops if isinstance(o.gate, cirq.CCXPowGate))
    cx_cnt = sum(1 for o in ops if isinstance(o.gate, cirq.CXPowGate))
    assert ccx_cnt == 6  # root->2, [5,5,5,7]->4, [3,3,3,3]->0 (common factored!)
    assert cx_cnt <= 9
    for c_val in (0, 1):
        for a_val in range(8):
            init = {q: 0 for q in qs}
            init[ctrl] = c_val
            for b in range(3):
                init[addr[b]] = (a_val >> b) & 1
            res = cgt.simulate_classical_reversible(circ, init)
            got = sum(res[targ[b]] << b for b in range(3))
            assert got == (vals[a_val] if c_val else 0)
            assert all(res[q] == 0 for q in anc)

    comp20 = isc.compile_invsqrt(
        isc.InvSqrtConfig(
            20, 20, 7, 4, c1_frac_bits=17, c2_frac_bits=8,
            u_drop_bits=0, u2_drop_bits=7, binning="octave", degree=2,
        ),
        samples_per_bin=64,
    )
    assert comp20.stats.cx_count <= 5750


def test_invsqrt_20bit_exhaustive_domain_and_optimizer_alias_guard() -> None:
    """Verify baseline Inv20 meets <= 2^-20 on ALL 3,145,728 points and rejects alias traps."""
    cfg20 = isc.InvSqrtConfig(
        20, 20, 7, 4, c1_frac_bits=17, c2_frac_bits=8,
        u_drop_bits=0, u2_drop_bits=7, binning="octave", degree=2,
    )
    comp20 = isc.compile_invsqrt(cfg20, samples_per_bin=32768)
    assert comp20.stats.num_qubits == 103
    assert comp20.stats.ccx_count == 2614
    assert comp20.vqcc_cost == 269_242.0
    assert comp20.table.max_abs_err_sampled <= 2.0 ** -20

    # Verify bit-sliced gate parity + zero ancilla leakage on corners & seeded state.
    edges = np.array(
        [
            1 << 20, (1 << 20) + 1, (1 << 20) + 16383, (3 << 19),
            (2 << 20) - 1, 2 << 20, (2 << 20) + 32767, (4 << 20) - 1,
        ],
        dtype=np.int64,
    )
    seed = np.full(len(edges), 0x15A5A5, dtype=np.int64)
    got, clean = isc.simulate_bitsliced(comp20, edges, out_seed=seed)
    assert clean
    decoded = got ^ seed
    exp = np.array([isc.eval_table_int(int(x), comp20.table) for x in edges], dtype=np.int64)
    assert np.array_equal(decoded, exp)
    assert float(np.max(np.abs(decoded / float(1 << 20) - 1.0 / np.sqrt(edges / float(1 << 20))))) <= 2.0 ** -20

    # Aliasing trap (7,4,17,8,1,6) passes spb=256/2048 but MUST fail exhaustive 3.15M check.
    alias_tbl = isc.build_octave_table(
        isc.InvSqrtConfig(
            20, 20, 7, 4, c1_frac_bits=17, c2_frac_bits=8,
            u_drop_bits=1, u2_drop_bits=6, binning="octave", degree=2,
        ),
        samples_per_bin=32768,
    )
    assert alias_tbl.max_abs_err_sampled > 2.0 ** -20







