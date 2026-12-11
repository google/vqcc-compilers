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

"""End-to-end Reed-Solomon DQI decoder tests (syndrome + key-eq + Chien + Forney)."""

from __future__ import annotations

import pytest
import dqi_full_decoder as dfd


@pytest.mark.parametrize("m,t", [(4, 2), (6, 4), (8, 6)])
@pytest.mark.parametrize("solver", ["eea", "bm", "bm_cached", "ibm"])
def test_full_rs_end_to_end_codeword_recovery(m: int, t: int, solver: str):
    st = dfd.benchmark_full_pipeline(m, t, solver=solver, trials=20, seed=99 + m + t)
    assert st.exact_codeword_rate == 1.0
    assert st.synd_toff == 0


def test_tower_bm_full_pipeline_crushes_schoolbook_eea():
    base = dfd.benchmark_full_pipeline(
        8, 8, solver="eea", backend="schoolbook", forney_mode="naive_n", trials=15, seed=7
    )
    opt_n = dfd.benchmark_full_pipeline(
        8, 8, solver="bm_cached", backend="karatsuba_tower", forney_mode="naive_n", trials=15, seed=7
    )
    assert base.exact_codeword_rate == 1.0 and opt_n.exact_codeword_rate == 1.0
    assert opt_n.tq_product * 3.0 < base.tq_product


def test_packed_pos_tree_beats_linear_packed_t_at_large_t():
    lin = dfd.benchmark_full_pipeline(
        8, 12, solver="bm_cached", backend="karatsuba_tower", forney_mode="packed_t", trials=10, seed=11
    )
    tree = dfd.benchmark_full_pipeline(
        8, 12, solver="bm_cached", backend="karatsuba_tower", forney_mode="packed_pos_tree", trials=10, seed=11
    )
    assert lin.exact_codeword_rate == 1.0 and tree.exact_codeword_rate == 1.0
    assert tree.forney_toff < lin.forney_toff or tree.peak_qubits <= lin.peak_qubits
