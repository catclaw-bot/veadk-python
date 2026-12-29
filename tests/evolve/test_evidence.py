# Copyright (c) 2025 Beijing Volcano Engine Technology Co., Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evidence keys must satisfy the control plane's original Run scope."""

import json
from types import SimpleNamespace

import pytest

from veadk.evolve.errors import WorkspaceError
from veadk.evolve.evidence import EvidencePipeline
from veadk.evolve.models import EvidenceSource


class EvidenceObjects:
    def __init__(self):
        self.writes = []

    async def put(self, data, *, namespace, media_type):
        self.writes.append((data, namespace, media_type))
        return {"key": "tenant/agent/" + namespace + "/object"}


@pytest.mark.asyncio
async def test_evidence_retains_original_run_id_in_cloud_prefix(tmp_path):
    objects = EvidenceObjects()
    context = SimpleNamespace(
        require_trajectory=True,
        case_dir=tmp_path,
        run_id="run-0123456789abcdefghij",
        attempt_id="attempt-0123456789abcdefghij",
    )
    raw = json.dumps(
        {
            "schema_version": "ATIF-v1.7",
            "agent": {"name": "fixture", "version": "1"},
            "steps": [{"step_id": 1, "source": "agent", "message": "actual output"}],
        }
    ).encode()
    trajectory, artifacts = await EvidencePipeline(objects).collect(
        context,
        EvidenceSource.from_bytes(
            raw, name="trajectory.json", media_type="application/json"
        ),
        [
            EvidenceSource.from_bytes(
                b"artifact bytes", name="result.txt", media_type="text/plain"
            )
        ],
    )
    for reference in [trajectory, *artifacts]:
        assert reference["key"].startswith(
            "tenant/agent/runs/run-0123456789abcdefghij/evidence/"
        )
    assert [item[0] for item in objects.writes] == [raw, b"artifact bytes"]


@pytest.mark.parametrize("run_id", ["../run", "nested/run", "", "/absolute"])
@pytest.mark.asyncio
async def test_evidence_rejects_run_ids_that_escape_one_path_segment(tmp_path, run_id):
    objects = EvidenceObjects()
    context = SimpleNamespace(
        require_trajectory=False, case_dir=tmp_path, run_id=run_id, attempt_id="attempt"
    )
    with pytest.raises(WorkspaceError):
        await EvidencePipeline(objects).collect(
            context, None, [EvidenceSource.from_bytes(b"bytes", name="result.txt")]
        )
    assert objects.writes == []
