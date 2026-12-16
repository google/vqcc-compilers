<!--
 Copyright 2026 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# VQCC Reversible Circuit Compilers

> **Disclaimer & Maintenance Status**: This repository is an **independent competition submission** for the [Google Quantum AI Verifiable Quantum Circuit Compilation (VQCC) challenge](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation). It is **not** an official Google Quantum AI baseline, product, or endorsement. This repository is actively maintained only through the competition close on **January 20, 2027**, after which it is planned to be archived (or moved to a personal fork under the Apache 2.0 license).

Clean-room reversible quantum circuit compilers, bit-sliced classical verifiers,
and Kickmix (`.kmx`) export utilities targeting the three benchmarks of the
Verifiable Quantum Circuit Compilation (VQCC) challenge:

1. **`invsqrt` (`1/sqrt(x)` on `[1, 4)`)** — `invsqrt_compiler.py`
   - Hardware-free unary QROM binning on `[1, 4)`: two-branch `octave` (`2^a` bins)
     and five-region `dyadic5` (`11 * 2^(a-4)` bins, `-31.25%` QROM bins: `176` vs
     `256` at `a=8`, `704` vs `1,024` at `a=10`), leaf-pair `CX` factoring, and
     sign-free monotonic zero-mask controlled `cUMA` Cuccaro subtraction
     (`3 CCX/bit`, no mask register) with DP-chosen triangular-tiled clean carry
     propagation.
   - Compile-time bias-compensated `(c0, |c1|)` integer minimax fitting,
     slope bit-width tightening (`c1_frac_bits`, dead `|c1| < 0.5` MSB removed),
     adaptive `acc - 0.5` offset compression (`-1 Q` unconditionally, `-2 Q` when
     `max(c0) < 2^wf`, zero-Toffoli `+0.5` copy-out), and zero dedicated `u_top_reg`
     (gated offset MSBs borrow `anc_pool[-1]`).
   - Verified fixed-point references (`T = 0`, zero ancilla leakage):
     - 10-bit `octave` (`a=5, g=3, c1=6, u_drop=1`): `0.9291 ULP`, `Q = 49`, `CCX = 466`, `Q*CCX = 22,834` (`1.728x` vs initial `39,468`).
     - 12-bit `octave` (`a=6, g=3, c1=8, u_drop=1`): `0.9377 ULP`, `Q = 58`, `CCX = 748`, `Q*CCX = 43,384` (`1.708x` vs initial `74,102`).
     - 16-bit `dyadic5` (`a=8, g=4, c1=12, u_drop=1`, `compact_acc` bin-0 refit + tight prefix batching + hierarchical QROM bit-factoring):
       `Q = 77`, `CCX = 1,618`, `CX = 4,043`, `Q*CCX = 124,586`
       (`1.651x` vs initial `205,722`; `compact_acc=False`: `Q = 79`, `CCX = 1,646`, `Q*CCX = 130,034`; `octave` `Q = 74`, `CCX = 1,914`).
     - 20-bit `dyadic5` (`a=10, g=4, c1=13, u_drop=1`, `1,024` samples/bin):
       `1.0000 ULP`, `Q = 91`, `CCX = 4,114`, `Q*CCX = 374,374` (`1.350x` vs initial `octave`
       `505,440`; wide-margin `g=5`: `0.9282 ULP`).
   - **Degree-2 Horner piecewise quadratic (`degree=2`) + low-`k` uncontrolled Cuccaro batching**: single QROM loads
     `(c0 - 0.5, |c1|, c2)` (`0 < c2 < 0.5`, dead MSB removed), batches narrow low-order
     `k` partial products in `anc_pool` with exact running-max prefix adder widths before 2-CCX/bit uncontrolled accumulation, and evaluates
     `c1 -= c2 * u` then `acc -= c1 * u` with exact adjoint uncompute:
     - 16-bit `octave` (`a=7, g=3, c1=12, c2=5, u=(1,6)`, exhaustive `196,608`-point verified):
       `1.0000 ULP <= 2^-16`, `Q = 79`, `CCX = 1,550`, `CX = 3,497`, `Q*CCX = 122,450`
       (beating Degree-1 `124,586`, `1.680x` vs initial `205,722`).
     - 20-bit `octave` (`a=7, g=4, c1=17, c2=8, u=(0,7)`, `compact_acc=True`, exhaustive `3,145,728`-point verified `1.0000 ULP`):
       `Q = 103`, `CCX = 2,614`, `CX = 5,701`,
       `Q*CCX = 269,242` (`-28.1%` vs Degree-1 `dyadic5` `374,374`; `1.877x` vs initial `octave` `505,440`).
     - 24-bit `octave` (`a=8, g=5, c1=21, c2=10, u=(1,7)`, `compact_acc=True`):
       `Q = 125 <= 128`, `CCX = 4,154`, `CX = 11,859`,
       `Q*CCX = 519,250` (`2.677x` lower `Q*CCX` vs Degree-1 `dyadic5` `1,389,856`).
2. **`dqi` (Reed-Solomon over `GF(2^12)`)** — `dqi_compiler.py`, `gf2_tower12.py`, `cirq_gf2_tower.py`, `gf2_circuits.py`, `register_allocator.py`, `reversible_bm_12.py`
   - Zero-ancilla 7-point `GF((2^3)^4)` Toom-4 `GF(2^12)` multiplication (**`42 CCX`**, down `-22.2%` from `54 CCX` Karatsuba / `-6.7%` vs `45 CCX` Toom-3, `0` ancillas, `36 Q`), plus `GF((2^2)^3)` Toom-3 for `m = 6` (`15 CCX` vs `18`).
   - Deferred-uncompute recursive `GF(((2^3)^2)^2)` clean tower inversion
     (**`102 CCX`**, `18` clean ancillas, `42 Q`), exhaustively verified over all `4,096`
     field elements for arbitrary degree-12 primitive polynomials.
   - Gate-level reversible in-place delta-log Berlekamp-Massey compiler
     (`dqi_compiler.py`, pure `{X, CX, CCX}`, `T = 0`, `.kmx` export, zero polynomial
     copy via 2-mul Feistel update, mirror-pair single-array packing of `sigma[1..L]`
     and reversed `B[1..r+1-L]` into `(2t - 1)` registers + 1 bit `b0` using
     `deg(sigma) + deg(B) <= r + 1`, zero-qubit `inv_reg` hoisting for `u_scale`,
     virtual log swap, deferred-uncompute tower inversion, implicit `sigma[0] = 1`):
     - Bit-sliced verified (both `packed=True` and `packed=False`, matching reference
       with strictly zero ancilla leakage on `0..t`-error RS syndromes and random
       uncorrectable vectors, plus exhaustive all-256 `GF(16), t=1` check) across
       `m in {4, 6, 8, 12}` and alternate primitive polynomials (`0x1053`, `0x1099`).
     - Official `GF(2^12), t=35` exact gate-level key-equation counts (verified
       identical to compiled circuits):
       - **Packed (`packed=True`, default, `-897 Q`, Babbush `_UnaryStepper` threshold
         walking + disjoint-lifetime `pool` aliasing over `tmp + step_h` + fused descending `6b` `step_l` with 0-CCX `le_j` clear & adaptive `step_r`/`step_l`/`le_const` `gt_jp` clear, single-pass Cuccaro `_emit_cond_reflect_l`, `_emit_le_const_pair` Step 2 ladder reuse, `r=1` zero-CCX `S[0]^2` discrepancy & `r=1..6` clean in-place `delta` clear (`-72 Q`, incl. true-BM `2L > r` rational reduction at `r=6`) + `r=2t-2` `drop_last` (`-12 Q`) & `c2_flag=tmp[0]` reuse + `drop_scale_inv` (`-12 Q`) via conditional `scale^-1` into `inv_reg` / zero-anc `m=12` split plan on `r=2t-2` & in-place `SWAP`-div on `r=2t-1`, consecutive BM jump invariant `b0_old & flag_r == 0` / `b0_old=1 ⇒ le_j=1` collapsing `j=1` across all `m>=4` & `r=1` `scale_inv`-free hoist + odd-`r` zero-`c2_flag`/`in_c3`/`s_u` & `r=1` / `6b half=1` / `6b j=1 (L=0 ⇒ u=1,v=0)` / `6a half=1` `gt_jp`-free mul-free branches, zero-`hit_q` swap, & `scale^=inv_reg` cond-XOR shift + 1-bit masked `j=1` + idle-log `s_u` hoisting + 1-bit `b0` opt + held `le_j` + zero-test pair + native `GF(2^3)^4` Toom-4 `42 CCX`/`602 CX` basis wrapping + `66 CCX` `inv_fwd` & `102 CCX` deferred-uncompute `inv_clean`)**: **`Q = 2,965`** (`io=1,260`, `anc=1,705`, `hist=801`), `CCX = 1,010,254`, `CX = 9,610,713`, `T = 0`.
       - Unpacked (`packed=False`, `r=1..2` & `r=2t-2` in-place `delta` clear, hoisted `inv_reg` + `scale_inv=scale^-1` + zero-test pair + deferred-uncompute `inv_clean`): `Q = 3,874`, `CCX = 812,860`.
      - **Unified end-to-end pure-quantum decoder (`compile_dqi_decoder`,
        `|synd> |loc_out, mag_out> -> |synd> |loc_out ^ roots, mag_out ^ mags>`)**:
        wires packed delta-log BM (with `bounded_deg_t=True` Step-1 degree-`<= t` truncation, identical on all `<= t`-error RS syndromes and strictly bijective with `0` ancilla leakage on all uncorrectable vectors) directly into streaming Chien search (`1` hit
        qubit, zero `hit[n]`, in-place one-hot `eq_q[0..t]` slot cursor &
        `0`-ancilla GF(2) 4-way transpose PLU poly-basis `alpha^-j` stepping) + zero-Pass-3 direct-XOR compacted Forney (`-420 Q`
        by dropping `mags_q`, zero-CCX Pass-2 `active_q` sweep from `eq_q`, plus native `GF(2^3)^4` Toom-4 `42 CCX`/`602 CX` interior basis wrapping & `66 CCX` `inv_fwd`), verified bit-sliced with nonzero `loc_seed`/`mag_seed`
        across `m in {4, 6, 12}` (`0..t` errors, uncorrectable syndromes, and `.kmx` execution):
        - `reuse_bm_anc=True` (optimal `Q^2 * T`): **`Q = 3,805`** (`io=1,680`,
          `sigma_buf=420`, `cf_anc=1,543 <= bm_anc=1,705`), **`CCX = 2,818,006`**,
          `CX = 38,235,216`, **`Q^2 * CCX = 4.080e13`** (`10.266x` vs Bennett-8 ref in `benchmark_suite`).
        - `reuse_bm_anc=False` (optimal `Q * T`): **`Q = 5,348`**, **`CCX = 1,890,822`**,
          `CX = 29,377,640`, **`Q * CCX = 1.011e10`**.
   - Interval-graph clean-ancilla pool allocator and exact Bennett checkpoint-pebbling
     DP optimizer (`register_allocator.py`) + classical reference verifier
     (`reversible_bm_12.py`).
3. **`dfthcsos` (Double-Factorized + Symmetry-Shift Chemistry)** — `dfthcsos_factorizer.py`, `select_swap_qrom.py`
   - Exact fixed-electron-number jointly convex symmetry shift (`L' = L - c_t * I`,
     guaranteed `Lambda_shifted <= Lambda_raw`) with zero sector energy error,
     exact Jordan-Wigner & Bravyi-Kitaev Pauli L1-norm / sector-spectrum invariance,
     zero extra quantum gates, and `factorize_from_leaves` avoiding `O(M^4)` memory.
   - Exact orbital-basis-preserving `SO(M)` eigenvector column + sign alignment
     (Hungarian + 5-mode prune-aware dynamic greedy QR fill-in pivot alignment +
     bundle-`k`-aware top-4 4-pass incremental suffix column-swap refinement +
     top-3 short-polish pre-selection and 4-tier incremental `min_dist` `(insert, rinsert, swap)` escalation with block-zero energy plateau
     tie-breaking (`z2_first`) and cross-bit-width `(tol, k_mode)` refinement reuse
     guaranteeing `U * W * U^T == L_t` without permuting orbital sites) +
     Givens pruning + `U_eff` sync.
   - Adaptive binary-tree unary-iteration `angle_k_<i>.kmx` QROM compiler
     (hierarchical subtree parity-split + parity-skip + subtree-local `GF(2)`
     CNOT basis transforms over a bounded coordinate-DP memo, `a <= 9` exact DP
     with `L == R` don't-care bit skipping, root constant XOR factoring, greedy
     hybrid fallback for `a >= 10`, and zero extra ancillas) + joint multi-leaf
     packing optimizer (`optimal_bundle_k_packs`, globally minimizing
     `max_l(Q_l) * sum_l(CCX_l)` with exact-cap lower-bound pruning on
     pruned/trimmed words strictly within `<= 128` logical qubits — `M=54`: `36.4%`
     pruned at `16b, tol=1e-3`, `Q=111 <= 128`, `4,576 CCX`, `cost=1.224e7`
     [`-52 CCX` vs root-basis adaptive]; `M=76, 16 leaves` at `14b, tol=1e-3, k=5`:
     `Q=89 <= 128`, `8,302 CCX`, `cost=1.190e8` [`-494 CCX` / `-5.62%` vs root-basis `8,796`]).
4. **Submission Serialization, Validation & Local Scoring** — `kickmix_bridge.py`, `package_submission.py`, `local_score.py`, `benchmark_suite.py`
   - Pure-reversible Cirq-to-`.kmx` serializer and scalar reversible simulator.
   - Atomic `.zip` builder validating contiguous `dfthcsos/angle_k_0..n-1` indices,
     required `.npz` arrays, and the `<= 128` logical-qubit cap.
   - 3-benchmark geometric-mean `.zip` scorer (`local_score.py`) with direct `.kmx`
     gate counting, `dqi` `R(eps)` polarity toggle, and analytic `d(ln Score)/d(ln x)`
     elasticities, plus end-to-end 3-benchmark `.zip` dry-run builder & official-scale
     frontier reporter (`benchmark_suite.py`, covering `M=54` & `M=76`).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
vqcc-benchmark --json
```

See `CONTRIBUTING.md` for CLA and pull-request guidelines.

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` for details.

## Security

Eligibility for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security) is determined by the [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
