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

"""Clean-room quantum register allocator & Bennett pebbling optimizer for Q^p * T.

Designed for Kaggle VQCC where Benchmark II (`dqi`, Reed-Solomon RS(4095, 4025, t=35)
over GF(2^12)) minimizes QUADRATIC qubit-time cost `R(eps) * Q^2 * T`, while
`invsqrt` and `dfthcsos` minimize linear `Q * T`.

Provides three deterministic, zero-external-dependency tools:
  1. `allocate_registers(lifespans)`: interval-graph clean-ancilla pool allocator
     with first-fit-decreasing placement, exact peak-qubit calculation, and strict
     non-overlap verification (`verify_allocation`).
  2. `optimal_pebble_dp(n_steps, base_q, step_q, step_t, q_exp=2)`: exact dynamic
     program computing the optimal Bennett/Knill reversible checkpoint-pebbling
     schedule for an `n_steps`-step sequential chain under `(base_q + k * step_q)^q_exp * T`.
  3. `compare_rs_q2t_architectures(...)`: end-to-end resource comparison for
     RS(n, k, t) over GF(2^m) grounded in verified gate-level primitive counts
     (default: RS(4095, 4025, t=35) over GF(2^12) with 54-CCX/0-anc Karatsuba mul
     and 114-CCX/18-anc deferred-uncompute tower inversion).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RegisterSpan:
    """Half-open lifetime `[birth, death)` of a logical clean-ancilla register."""

    name: str
    width: int
    birth: int
    death: int
    pinned: bool = False  # True for persistent I/O registers (never recycled)

    def __post_init__(self) -> None:
        if self.width < 1:
            raise ValueError(f"Register {self.name!r} width must be >= 1, got {self.width}")
        if self.death <= self.birth:
            raise ValueError(
                f"Register {self.name!r} requires birth < death, got [{self.birth}, {self.death})"
            )


@dataclass(frozen=True)
class AllocationResult:
    """Physical qubit slot assignments `[offset, offset + width)` and savings."""

    offsets: dict[str, int]
    spans: dict[str, RegisterSpan]
    peak_qubits: int
    naive_total_qubits: int
    liveness_lower_bound: int

    @property
    def fragmentation_qubits(self) -> int:
        return self.peak_qubits - self.liveness_lower_bound

    @property
    def saved_qubits(self) -> int:
        return self.naive_total_qubits - self.peak_qubits

    def cost_ratio_vs_naive(self, q_exp: int = 2) -> float:
        if self.peak_qubits == 0:
            return 1.0
        return (self.naive_total_qubits / self.peak_qubits) ** q_exp


def max_live_qubits(spans: Sequence[RegisterSpan]) -> int:
    """Exact sweep-line lower bound on simultaneously live qubits."""
    events: list[tuple[int, int]] = []
    for sp in spans:
        events.append((sp.birth, sp.width))
        events.append((sp.death, -sp.width))
    # Process deaths (-width) before births (+width) at identical timestamps.
    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    peak = 0
    for _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur
    return peak


def _overlaps(a: RegisterSpan, b: RegisterSpan) -> bool:
    return a.birth < b.death and b.birth < a.death


def allocate_registers(
    spans: Sequence[RegisterSpan],
    strategy: str = "width_desc",
) -> AllocationResult:
    """Assign contiguous `[offset, offset + width)` qubit ranges with zero aliasing.

    Pinned registers are placed first at `[0, sum(pinned.width))`. Clean-ancilla
    registers are then packed via lowest-gap first-fit under the chosen ordering:
      - `width_desc`: widest registers first (classic DSI/strip-packing heuristic).
      - `birth_asc`: chronological left-edge first.
      - `duration_desc`: longest-lived registers first.
      - `best`: runs all three orderings and returns the minimum `peak_qubits`.
    """
    if strategy == "best":
        cands = [
            allocate_registers(spans, s)
            for s in ("width_desc", "birth_asc", "duration_desc")
        ]
        return min(cands, key=lambda r: (r.peak_qubits, r.fragmentation_qubits))

    seen: set[str] = set()
    for sp in spans:
        if sp.name in seen:
            raise ValueError(f"Duplicate register name: {sp.name!r}")
        seen.add(sp.name)

    pinned = [sp for sp in spans if sp.pinned]
    recyclable = [sp for sp in spans if not sp.pinned]

    if strategy == "width_desc":
        recyclable.sort(key=lambda s: (-s.width, s.birth, -(s.death - s.birth), s.name))
    elif strategy == "birth_asc":
        recyclable.sort(key=lambda s: (s.birth, -s.width, s.name))
    elif strategy == "duration_desc":
        recyclable.sort(key=lambda s: (-(s.death - s.birth), -s.width, s.birth, s.name))
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    offsets: dict[str, int] = {}
    placed: list[tuple[RegisterSpan, int, int]] = []  # (span, lo, hi)
    cursor = 0
    for sp in pinned:
        offsets[sp.name] = cursor
        placed.append((sp, cursor, cursor + sp.width))
        cursor += sp.width

    for sp in recyclable:
        blocked = sorted(
            (lo, hi) for other, lo, hi in placed if other.pinned or _overlaps(sp, other)
        )
        # First-fit lowest contiguous free gap of size >= sp.width.
        pos = cursor
        for lo, hi in blocked:
            if hi <= pos:
                continue
            if lo - pos >= sp.width:
                break
            pos = max(pos, hi)
        offsets[sp.name] = pos
        placed.append((sp, pos, pos + sp.width))

    peak = max((hi for _, _, hi in placed), default=0)
    naive = sum(sp.width for sp in spans)
    lb = max_live_qubits(spans)
    res = AllocationResult(
        offsets=offsets,
        spans={sp.name: sp for sp in spans},
        peak_qubits=peak,
        naive_total_qubits=naive,
        liveness_lower_bound=lb,
    )
    verify_allocation(res)
    return res


def verify_allocation(res: AllocationResult) -> None:
    """Assert zero qubit aliasing between any two overlapping registers."""
    items = list(res.spans.values())
    for i in range(len(items)):
        a = items[i]
        alo = res.offsets[a.name]
        ahi = alo + a.width
        if alo < 0 or ahi > res.peak_qubits:
            raise AssertionError(f"Register {a.name!r} out of bounds [{alo}, {ahi}) vs {res.peak_qubits}")
        for j in range(i + 1, len(items)):
            b = items[j]
            if not (a.pinned or b.pinned or _overlaps(a, b)):
                continue
            blo = res.offsets[b.name]
            bhi = blo + b.width
            if alo < bhi and blo < ahi:
                raise AssertionError(
                    f"Aliasing between {a.name!r}[{alo},{ahi}) and {b.name!r}[{blo},{bhi})"
                )


@dataclass(frozen=True)
class PebblePlan:
    """Optimal reversible checkpoint-pebbling plan for an `n_steps` sequential chain."""

    n_steps: int
    max_pebbles: int
    forward_plus_inverse_evals: int
    peak_qubits: int
    total_toffolis: int
    objective_cost: float
    q_exp: int
    split_points: tuple[int, ...]  # top-level recursive split positions (informative)


def min_pebble_evals_table(n_steps: int, max_pebbles: int) -> list[list[int]]:
    """Exact DP table `W[k][L]` = min (fwd + inv) step evals to compute & keep step L clean.

    Model: standard Bennett clean-uncompute reversible pebble game on a line 0 -> L
    where starting state 0 is already pinned (not counted in `k`), the final output L
    remains pebbled using 1 of the `k` pebbles, and all intermediate pebbles 1..L-1 are
    uncomputed back to |0>.
      - Base: W[k][0] = 0 for all k >= 0; W[k][1] = 1 for all k >= 1 (compute 0->1).
      - Recurrence for L >= 2, k >= 2:
          Choose checkpoint m in 1..L-1:
            1. Compute 0 -> m cleanly leaving pebble at m:       W[k][m]
            2. Compute m -> L cleanly leaving pebble at L
               (with m holding 1 pebble, so k - 1 remain):       W[k - 1][L - m]
            3. Uncompute 0 -> m cleanly freeing pebble at m
               (with L holding 1 pebble, so k - 1 remain):       U[k - 1][m]
        where `U[k][m]` = min evals to toggle (compute or uncompute) pebble m using `k`
        available pebbles (including the target pebble slot m itself). Note `U[k][m] == W[k][m]`!
        Wait: when uncomputing m while L stays pebbled, m ALREADY occupies 1 of the `k` pebbles,
        so `k - 1` pebbles are available including m itself -> exact cost `W[k - 1][m]`!
    """
    inf = 10**18
    W = [[inf] * (n_steps + 1) for _ in range(max_pebbles + 1)]
    for k in range(max_pebbles + 1):
        W[k][0] = 0
    for k in range(1, max_pebbles + 1):
        if n_steps >= 1:
            W[k][1] = 1
    for k in range(2, max_pebbles + 1):
        for L in range(2, n_steps + 1):
            best = inf
            wk = W[k]
            wkm1 = W[k - 1]
            for m in range(1, L):
                c = wk[m] + wkm1[L - m] + wkm1[m]
                if c < best:
                    best = c
            wk[L] = best
    return W


def optimal_pebble_dp(
    n_steps: int,
    base_q: int,
    step_q: int,
    step_t: int,
    q_exp: int = 2,
    include_final_uncompute: bool = True,
    max_pebbles_cap: int | None = None,
) -> PebblePlan:
    """Find pebble count `k` minimizing `(base_q + k * step_q)^q_exp * (evals * step_t)`.

    If `include_final_uncompute` is True, charges `2 * W[k][n_steps]` (compute final
    output cleanly, copy out via 0-CCX CX, then mirror-uncompute the final pebble).
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if step_q < 0 or step_t < 0 or base_q < 0:
        raise ValueError("base_q, step_q, step_t must be non-negative")
    k_cap = n_steps if max_pebbles_cap is None else min(n_steps, max_pebbles_cap)
    if n_steps >= 2 and k_cap < 2:
        raise ValueError("Need max_pebbles_cap >= 2 for n_steps >= 2")

    W = min_pebble_evals_table(n_steps, k_cap)
    mult = 2 if include_final_uncompute else 1
    inf = 10**18

    best_plan: PebblePlan | None = None
    for k in range(1, k_cap + 1):
        w_val = W[k][n_steps]
        if w_val >= inf:
            continue
        evals = mult * w_val
        q_tot = base_q + k * step_q
        t_tot = evals * step_t
        obj = (float(q_tot) ** q_exp) * float(t_tot)
        if best_plan is None or obj < best_plan.objective_cost:
            # Reconstruct first-level optimal split points for interpretability.
            splits: list[int] = []
            cur_k, cur_l = k, n_steps
            while cur_l >= 2 and cur_k >= 2:
                best_m = min(
                    range(1, cur_l),
                    key=lambda m: W[cur_k][m] + W[cur_k - 1][cur_l - m] + W[cur_k - 1][m],
                )
                splits.append(best_m)
                cur_l -= best_m
                cur_k -= 1
            best_plan = PebblePlan(
                n_steps=n_steps,
                max_pebbles=k,
                forward_plus_inverse_evals=evals,
                peak_qubits=q_tot,
                total_toffolis=t_tot,
                objective_cost=obj,
                q_exp=q_exp,
                split_points=tuple(splits),
            )
    assert best_plan is not None
    return best_plan


@dataclass(frozen=True)
class FieldPrimitiveCost:
    """Verified gate-level reversible GF(2^m) arithmetic costs."""

    m: int
    mul_ccx: int
    mul_anc: int
    inv_ccx: int
    inv_anc: int


# Exact verified gf2_tower12.py primitive counts for GF(2^12).
GF4096_VERIFIED = FieldPrimitiveCost(
    m=12,
    mul_ccx=54,   # zero-ancilla Karatsuba (0 anc, 36 total Q)
    mul_anc=0,
    inv_ccx=114,  # deferred-uncompute GF(((2^3)^2)^2) tower inv (18 clean anc, 42 Q)
    inv_anc=18,
)


@dataclass(frozen=True)
class RSDecoderEstimate:
    """End-to-end RS(n, k, t) decoder Q, CCX, Q*T, and Q^2*T under coherent execution."""

    label: str
    io_mode: str
    solver: str
    forney_mode: str
    pebbles_used: int
    peak_qubits: int
    key_eq_ccx: int
    chien_ccx: int
    forney_ccx: int
    total_ccx: int
    qt_cost: float
    q2t_cost: float


def estimate_rs_decoder(
    label: str,
    n: int = 4095,
    t: int = 35,
    prim: FieldPrimitiveCost = GF4096_VERIFIED,
    io_mode: str = "syndrome_sparse",
    solver: str = "bm",
    forney_mode: str = "streaming_compacted",
    pebble: bool = True,
    q_exp: int = 2,
) -> RSDecoderEstimate:
    """Estimate end-to-end coherent RS(n, n-2t, t) resources using verified GF(2^m) costs.

    io_mode:
      - `syndrome_sparse`: DQI syndrome input (`2t*m` Q) -> `<=t` sparse `(pos, val)` pairs (`2t*m` Q).
      - `syndrome_only_sigma`: syndrome input (`2t*m` Q) -> error locator `sigma` (`t*m` Q).
      - `full_codeword`: full `n`-symbol received word (`n*m` Q) corrected in-place.
    solver:
      - `bm`: coherent Berlekamp-Massey (`2t` steps, 1 inv + `(2t+1)` muls/step).
      - `ibm`: inversionless Berlekamp-Massey (`2t` steps, 0 inv + `(3t+2)` muls/step).
      - `eea`: extended Euclidean (`2t` steps, 1 inv + `(2t+2)` muls/step + degree mux).
    forney_mode:
      - `streaming_compacted`: virtual-permutation Chien (`0` `n`-bit flag reg!), packs
        `<= t` roots on the fly, runs `t` Horner/Forney evaluations (`t` tower inversions).
      - `naive_n`: evaluates Omega/sigma' at all `n` positions (`n` tower inversions).
    """
    m = prim.m
    two_t = 2 * t
    if io_mode == "syndrome_sparse":
        io_q = two_t * m + two_t * m  # 2t syndrome + t*(pos_m + val_m)
    elif io_mode == "syndrome_only_sigma":
        io_q = two_t * m + t * m
    elif io_mode == "full_codeword":
        io_q = n * m + two_t * m
    else:
        raise ValueError(f"Unknown io_mode: {io_mode!r}")

    # Key-equation state snapshot size per BM/iBM/EEA step:
    # sigma (t+1), B (t+1), scalar delta/b (1), length L (ceil(log2(2t+1))).
    len_bits = (two_t + 1).bit_length()
    if solver == "bm":
        step_state_q = (2 * (t + 1) + 1) * m + len_bits
        # Discrepancy (t muls) + inv (1) + scale factor (1 mul) + poly update (t muls) + CSWAP mux
        step_ccx = (2 * t + 1) * prim.mul_ccx + prim.inv_ccx + 2 * (t + 1) * m
        step_scratch_q = 2 * m + prim.inv_anc
    elif solver == "ibm":
        step_state_q = (2 * (t + 1) + 1) * m + len_bits
        # Discrepancy (t muls) + gamma*sigma (t+1) + delta*B (t+1) + CSWAP mux (no inv!)
        step_ccx = (3 * t + 2) * prim.mul_ccx + 2 * (t + 1) * m
        step_scratch_q = 2 * m
    elif solver == "eea":
        step_state_q = (4 * (t + 1)) * m + 2 * len_bits
        step_ccx = (2 * t + 2) * prim.mul_ccx + prim.inv_ccx + 4 * (t + 1) * m
        step_scratch_q = 2 * m + prim.inv_anc
    else:
        raise ValueError(f"Unknown solver: {solver!r}")

    sigma_out_q = (t + 1) * m
    base_key_q = io_q + sigma_out_q + step_scratch_q

    if pebble:
        plan = optimal_pebble_dp(
            n_steps=two_t,
            base_q=base_key_q,
            step_q=step_state_q,
            step_t=step_ccx,
            q_exp=q_exp,
            include_final_uncompute=True,
        )
        pebbles_used = plan.max_pebbles
        key_peak_q = plan.peak_qubits
        key_eq_ccx = plan.total_toffolis
    else:
        pebbles_used = two_t
        key_peak_q = base_key_q + two_t * step_state_q
        key_eq_ccx = 2 * two_t * step_ccx

    if io_mode == "syndrome_only_sigma":
        chien_ccx = 0
        forney_ccx = 0
        peak_q = key_peak_q
    else:
        # Virtual-permutation Chien: constant alpha^-i stepping is CNOT-only (0 CCX!).
        # Each position does 1 m-bit zero-test (2*(m-1) CCX compute+uncompute).
        chien_ccx = 2 * n * (m - 1)
        omega_ccx = 2 * (t * (t + 1) // 2) * prim.mul_ccx
        if forney_mode == "streaming_compacted":
            # Exact conservative unary-routed write into t slots of m bits:
            cnt_bits = (t + 1).bit_length()
            pack_ccx = 2 * n * (t + m + cnt_bits)
            # t slots: Horner eval Omega (t muls) + sigma' (t/2 muls) + 1 inv + 1 mul (compute+uncompute)
            slot_ccx = 2 * t * ((t + t // 2 + 1) * prim.mul_ccx + prim.inv_ccx)
            forney_ccx = omega_ccx + pack_ccx + slot_ccx
            # Phase-reused ancillas after key_eq is uncomputed (only sigma + omega + roots live):
            cf_peak_q = (
                io_q
                + sigma_out_q
                + t * m          # omega(x)
                + t * m          # packed roots X_j^-1 (or directly in sparse output)
                + (t + 1) * m    # stepping copy of sigma
                + 2 * m + prim.inv_anc + cnt_bits + m
            )
        elif forney_mode == "naive_n":
            forney_ccx = omega_ccx + 2 * n * (prim.inv_ccx + prim.mul_ccx)
            cf_peak_q = io_q + sigma_out_q + t * m + 2 * (t + 1) * m + 2 * m + prim.inv_anc + n
        else:
            raise ValueError(f"Unknown forney_mode: {forney_mode!r}")

        # Build explicit interval-graph allocation checking phase reuse between KeyEq and CF.
        alloc = allocate_registers(
            [
                RegisterSpan("io", io_q, 0, 3, pinned=True),
                RegisterSpan("sigma", sigma_out_q, 0, 3),
                RegisterSpan("key_eq_work", key_peak_q - io_q - sigma_out_q, 0, 1),
                RegisterSpan("cf_work", max(1, cf_peak_q - io_q - sigma_out_q), 1, 2),
                # Final mirror-uncompute of key_eq reuses exact same pool at [2, 3)!
                RegisterSpan("key_eq_uncomp", key_peak_q - io_q - sigma_out_q, 2, 3),
            ],
            strategy="best",
        )
        peak_q = alloc.peak_qubits

    total_ccx = key_eq_ccx + chien_ccx + forney_ccx
    qt = float(peak_q) * float(total_ccx)
    q2t = float(peak_q) * float(peak_q) * float(total_ccx)
    return RSDecoderEstimate(
        label=label,
        io_mode=io_mode,
        solver=solver,
        forney_mode=forney_mode,
        pebbles_used=pebbles_used,
        peak_qubits=peak_q,
        key_eq_ccx=key_eq_ccx,
        chien_ccx=chien_ccx,
        forney_ccx=forney_ccx,
        total_ccx=total_ccx,
        qt_cost=qt,
        q2t_cost=q2t,
    )


def compare_rs4095_q2t() -> list[RSDecoderEstimate]:
    """Compare key RS(4095, 4025, t=35) over GF(2^12) architectures sorted by Q^2 * T."""
    configs = [
        ("full_cw_bm_nopebble_naive", "full_codeword", "bm", "naive_n", False),
        ("synd_bm_nopebble_naive", "syndrome_sparse", "bm", "naive_n", False),
        ("synd_bm_nopebble_compact", "syndrome_sparse", "bm", "streaming_compacted", False),
        ("synd_eea_pebble_compact", "syndrome_sparse", "eea", "streaming_compacted", True),
        ("synd_ibm_pebble_compact", "syndrome_sparse", "ibm", "streaming_compacted", True),
        ("synd_bm_pebble_naive", "syndrome_sparse", "bm", "naive_n", True),
        ("synd_bm_pebble_compact", "syndrome_sparse", "bm", "streaming_compacted", True),
    ]
    out = [
        estimate_rs_decoder(lbl, io_mode=io_m, solver=sol, forney_mode=fm, pebble=peb, q_exp=2)
        for lbl, io_m, sol, fm, peb in configs
    ]
    out.sort(key=lambda r: r.q2t_cost)
    return out
