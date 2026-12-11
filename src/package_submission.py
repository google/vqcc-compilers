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

"""Clean-room Kaggle VQCC submission .zip packager and structural validator.

Enforces the published competition archive contract:
  - invsqrt.kmb (or .kmx)
  - dqi.kmb (or .kmx)
  - dfthcsos/angle_k_0 .. angle_k_<n-1> (.kmb or .kmx, contiguous, ZERO gaps!)
  - dfthcsos/submission.npz containing required factorization arrays
    (U, W, H2_I, H1_I, Hsym_lower, tree_edges)
  - Hard width check: every .kmx angle_k_* circuit has <= 128 logical qubits!
"""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
import numpy as np

REQUIRED_NPZ_KEYS = frozenset({"U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges"})
DFTHCSOS_MAX_QUBITS = 128
_ANGLE_RE = re.compile(r"^dfthcsos/angle_k_(\d+)\.(kmb|kmx)$")
_QUBIT_RE = re.compile(r"\bq(\d+)\b")


def kmx_max_qubits(kmx_text: str) -> int:
    """Return number of distinct q<idx> identifiers referenced in a .kmx circuit."""
    ids = {int(m.group(1)) for m in _QUBIT_RE.finditer(kmx_text)}
    return len(ids)


def validate_submission_zip(zip_path: str | Path) -> dict:
    """Validate structure, contiguous angle indices, npz keys, and <=128Q cap."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(zp)
    errors: list[str] = []
    angle_indices: list[int] = []
    max_angle_q = 0

    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        for base in ("invsqrt", "dqi"):
            has_kmb = f"{base}.kmb" in names
            has_kmx = f"{base}.kmx" in names
            if not (has_kmb or has_kmx):
                errors.append(f"Missing {base}.kmb or {base}.kmx")
            elif has_kmb and has_kmx:
                errors.append(f"Duplicate {base}.kmb and {base}.kmx")

        npz_name = None
        for cand in ("dfthcsos/submission.npz", "submission.npz"):
            if cand in names:
                npz_name = cand
                break
        if npz_name is None:
            errors.append("Missing dfthcsos/submission.npz")
        else:
            with zf.open(npz_name) as nf:
                with np.load(nf, allow_pickle=False) as data:
                    missing = sorted(REQUIRED_NPZ_KEYS - set(data.files))
                    if missing:
                        errors.append(f"{npz_name} missing keys: {missing}")

        for name in sorted(names):
            m = _ANGLE_RE.match(name)
            if m:
                idx = int(m.group(1))
                ext = m.group(2)
                angle_indices.append(idx)
                if ext == "kmx":
                    q_cnt = kmx_max_qubits(zf.read(name).decode("utf-8"))
                    max_angle_q = max(max_angle_q, q_cnt)
                    if q_cnt > DFTHCSOS_MAX_QUBITS:
                        errors.append(
                            f"{name} uses {q_cnt} qubits > hard cap {DFTHCSOS_MAX_QUBITS}"
                        )

    if not angle_indices:
        errors.append("No dfthcsos/angle_k_<i>.(kmb|kmx) files found")
    else:
        angle_indices.sort()
        expected = list(range(len(angle_indices)))
        if angle_indices != expected:
            errors.append(
                f"Non-contiguous angle_k indices: got {angle_indices[:10]}... (count={len(angle_indices)})"
            )

    return {
        "ok": not errors,
        "errors": errors,
        "n_angle_circuits": len(angle_indices),
        "max_angle_kmx_qubits": max_angle_q,
        "npz_path": npz_name,
        "size_bytes": zp.stat().st_size,
    }


def build_submission_zip(
    out_zip: str | Path,
    invsqrt_path: str | Path,
    dqi_path: str | Path,
    angle_paths: list[str | Path],
    npz_path: str | Path,
    npz_in_subdir: bool = True,
) -> dict:
    """Atomically write and validate a Kaggle VQCC submission archive."""
    out_p = Path(out_zip)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".zip.tmp")

    def _ext(p: Path) -> str:
        suf = p.suffix.lower()
        if suf not in (".kmb", ".kmx"):
            raise ValueError(f"Expected .kmb or .kmx, got {p}")
        return suf

    with zipfile.ZipFile(tmp_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        inv_p = Path(invsqrt_path)
        dqi_p = Path(dqi_path)
        zf.write(inv_p, f"invsqrt{_ext(inv_p)}")
        zf.write(dqi_p, f"dqi{_ext(dqi_p)}")
        for i, ap in enumerate(angle_paths):
            ap_p = Path(ap)
            zf.write(ap_p, f"dfthcsos/angle_k_{i}{_ext(ap_p)}")
        zf.write(Path(npz_path), "dfthcsos/submission.npz" if npz_in_subdir else "submission.npz")

    report = validate_submission_zip(tmp_p)
    if not report["ok"]:
        tmp_p.unlink(missing_ok=True)
        raise ValueError(f"Submission validation failed: {report['errors']}")
    os.replace(tmp_p, out_p)
    return report
