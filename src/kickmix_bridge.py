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

"""Clean-room parameter-agnostic serializer from Cirq circuits to Kickmix (.kmx).

Uses only standard library + open-source Cirq so this module can be exported directly
into the public Apache-2.0 repository for Kaggle VQCC without internal dependencies.

Supported reversible gate set (matches open-source kickmix .kmx text syntax):
  - REGISTER r<i> "<name>"
  - APPEND_TO_REGISTER q<j> r<i>
  - X, CX, CCX, CZ, CCZ, SWAP, CSWAP, Z, S, T, T_DAG, R (reset)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence
import cirq

DFTHCSOS_MAX_ANGLE_QUBITS = 128


@dataclass(frozen=True)
class KmxStats:
    num_qubits: int
    num_ops: int
    x_count: int
    cx_count: int
    ccx_count: int
    cz_count: int
    ccz_count: int
    swap_count: int
    cswap_count: int
    t_count: int

    @property
    def toffoli_equiv(self) -> float:
        """Gate cost C = Toffolis + T/4 used in Kaggle VQCC invsqrt benchmark."""
        toff = self.ccx_count + self.ccz_count + self.cswap_count
        return toff + 0.25 * self.t_count


def _gate_to_kmx(op: cirq.Operation, q_idx: Mapping[cirq.Qid, int]) -> tuple[str, str]:
    """Map one Cirq operation to (op_kind, kmx_line)."""
    gate = op.gate
    qs = [f"q{q_idx[q]}" for q in op.qubits]
    if gate == cirq.X:
        return "X", f"X {qs[0]}"
    if gate == cirq.Z:
        return "Z", f"Z {qs[0]}"
    if gate == cirq.S:
        return "S", f"S {qs[0]}"
    if gate == cirq.T:
        return "T", f"T {qs[0]}"
    if gate == cirq.T ** -1:
        return "T_DAG", f"T_DAG {qs[0]}"
    if gate in (cirq.CNOT, cirq.CX):
        return "CX", f"CX {qs[0]} {qs[1]}"
    if gate == cirq.CZ:
        return "CZ", f"CZ {qs[0]} {qs[1]}"
    if gate == cirq.SWAP:
        return "SWAP", f"SWAP {qs[0]} {qs[1]}"
    if gate in (cirq.TOFFOLI, cirq.CCX):
        return "CCX", f"CCX {qs[0]} {qs[1]} {qs[2]}"
    if gate == cirq.CCZ:
        return "CCZ", f"CCZ {qs[0]} {qs[1]} {qs[2]}"
    if gate in (cirq.FREDKIN, cirq.CSWAP):
        return "CSWAP", f"CSWAP {qs[0]} {qs[1]} {qs[2]}"
    if isinstance(gate, cirq.ResetChannel):
        return "R", f"R {qs[0]}"
    raise ValueError(f"Unsupported Cirq gate for .kmx export: {op!r}")


def cirq_to_kmx(
    circuit: cirq.Circuit,
    registers: Mapping[str, Sequence[cirq.Qid]] | None = None,
    max_qubits: int | None = None,
) -> tuple[str, KmxStats]:
    """Serialize a Cirq circuit into open-source Kickmix (.kmx) text and exact stats.

    Args:
        circuit: Input Cirq circuit containing supported reversible/diagonal gates.
        registers: Optional ordered mapping from register name -> sequence of qubits.
            Any circuit qubits not listed in `registers` are still assigned indices.
        max_qubits: Optional hard width limit (e.g. 128 for dfthcsos angle_k_* circuits).
    """
    q_idx: dict[cirq.Qid, int] = {}
    lines: list[str] = []

    if registers:
        for reg_i, (reg_name, qids) in enumerate(registers.items()):
            lines.append(f'REGISTER r{reg_i} "{reg_name}"')
            for q in qids:
                if q not in q_idx:
                    q_idx[q] = len(q_idx)
                lines.append(f"APPEND_TO_REGISTER q{q_idx[q]} r{reg_i}")

    for q in sorted(circuit.all_qubits()):
        if q not in q_idx:
            q_idx[q] = len(q_idx)

    if max_qubits is not None and len(q_idx) > max_qubits:
        raise ValueError(
            f"Circuit width {len(q_idx)} exceeds hard limit max_qubits={max_qubits}"
        )

    counts = {
        "X": 0,
        "CX": 0,
        "CCX": 0,
        "CZ": 0,
        "CCZ": 0,
        "SWAP": 0,
        "CSWAP": 0,
        "T": 0,
        "T_DAG": 0,
        "Z": 0,
        "S": 0,
        "R": 0,
    }
    num_ops = 0
    for op in circuit.all_operations():
        kind, line = _gate_to_kmx(op, q_idx)
        counts[kind] += 1
        num_ops += 1
        lines.append(line)

    stats = KmxStats(
        num_qubits=len(q_idx),
        num_ops=num_ops,
        x_count=counts["X"],
        cx_count=counts["CX"],
        ccx_count=counts["CCX"],
        cz_count=counts["CZ"],
        ccz_count=counts["CCZ"],
        swap_count=counts["SWAP"],
        cswap_count=counts["CSWAP"],
        t_count=counts["T"] + counts["T_DAG"],
    )
    return "\n".join(lines) + ("\n" if lines else ""), stats


def simulate_reversible_kmx(kmx_text: str, init_bits: int) -> int:
    """Fast classical bit-mask verifier for reversible X/CX/CCX/SWAP/CSWAP .kmx text."""
    state = int(init_bits)
    for raw in kmx_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        op = parts[0]
        if op in ("REGISTER", "APPEND_TO_REGISTER", "Z", "CZ", "CCZ", "S", "T", "T_DAG"):
            continue
        qs = [int(tok[1:]) for tok in parts[1:]]
        if op == "X":
            state ^= 1 << qs[0]
        elif op == "CX":
            if (state >> qs[0]) & 1:
                state ^= 1 << qs[1]
        elif op == "CCX":
            if ((state >> qs[0]) & 1) and ((state >> qs[1]) & 1):
                state ^= 1 << qs[2]
        elif op == "SWAP":
            b0 = (state >> qs[0]) & 1
            b1 = (state >> qs[1]) & 1
            if b0 != b1:
                state ^= (1 << qs[0]) | (1 << qs[1])
        elif op == "CSWAP":
            if (state >> qs[0]) & 1:
                b1 = (state >> qs[1]) & 1
                b2 = (state >> qs[2]) & 1
                if b1 != b2:
                    state ^= (1 << qs[1]) | (1 << qs[2])
        elif op == "R":
            state &= ~(1 << qs[0])
        else:
            raise ValueError(f"Unsupported op in simulator: {line}")
    return state


def invsqrt_cost(q: int, toffolis: int, t_gates: int = 0) -> float:
    return float(q) * (float(toffolis) + 0.25 * float(t_gates))


def dqi_r_penalty(eps: float) -> float:
    """Published Kaggle VQCC R(eps) = ln(2) - ln(0.5 + 2*eps) for 0 <= eps < 0.25.

    NOTE: Decreases monotonically with eps; verify numerator vs denominator polarity
    against the official Kaggle evaluation script once downloaded in Phase 0.
    """
    if not (0.0 <= eps < 0.25):
        raise ValueError(f"eps must lie in [0, 0.25), got {eps}")
    return math.log(2.0) - math.log(0.5 + 2.0 * eps)


def dqi_cost(q: int, toffolis: int, eps_upper: float, invert_r: bool = False) -> float:
    r_val = dqi_r_penalty(eps_upper)
    factor = (1.0 / r_val) if invert_r else r_val
    return factor * float(q * q) * float(toffolis)


def dfthcsos_lambda_eff(e_gap: float, lam: float) -> float:
    """Verified qubitization effective lambda: sqrt(E_gap * (2 * Lambda - E_gap))."""
    inner = e_gap * (2.0 * lam - e_gap)
    if inner <= 0.0:
        raise ValueError(f"Invalid (e_gap={e_gap}, lam={lam}): inner={inner} <= 0")
    return math.sqrt(inner)


def dfthcsos_cost(e_gap: float, lam: float, toffolis: int, q: int) -> float:
    return dfthcsos_lambda_eff(e_gap, lam) * float(toffolis) * float(q)


def geometric_mean_score(ratios: Sequence[float]) -> float:
    if len(ratios) != 3 or any(r <= 0.0 for r in ratios):
        raise ValueError(f"Expected 3 strictly positive ratios, got {ratios}")
    return (ratios[0] * ratios[1] * ratios[2]) ** (1.0 / 3.0)
