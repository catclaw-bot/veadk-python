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

"""A task-selected input column is frozen across builds; original rows are retained."""

import json

import pytest

from veadk.evolve.adapters.veadk import VeadkAdapter

from .test_veadk import agent_factory, metadata_factory


@pytest.mark.asyncio
async def test_prepare_persists_task_input_field_and_exposes_it_after_context_rebuild(
    execution,
):
    _, _, executor, gateway, _, target, first = execution
    task = gateway.task(
        "PrepareRun",
        {
            "targetRef": target,
            "workspaceSnapshot": first,
            "adapterConfig": {"inputField": "question"},
            "targetInputField": "prompt",
        },
    )
    fact = await executor.execute(task)
    assert fact["state"] == "SUCCEEDED", fact
    run = executor.store.get("run/" + task["runId"])
    assert run.get("targetInputField") == "prompt"
    # Recreate the execution context from durable state, as UpdateSkill/recovery do.
    from veadk.evolve.models import EvolveTargetRef

    ctx = executor._context(run, EvolveTargetRef.from_dict(target), "act", 1, 123456789)
    assert ctx.target_input_field == "prompt"
    assert dict(ctx.adapter_config) == {"inputField": "question"}


def test_init_defaults_to_input_without_changing_explicit_legacy_field(
    tmp_path, monkeypatch
):
    from .test_integration import init_args, invoke

    args, output, _, _ = init_args(tmp_path)
    assert invoke(monkeypatch, args) == 0
    spec = json.loads((output / "integration.json").read_text())
    assert spec["inputField"] == "input"
    other = list(args)
    other[other.index("--output") + 1] = str(output.parent / "explicit-legacy")
    assert invoke(monkeypatch, other + ["--input-field", "question"]) == 0
    assert (
        json.loads((output.parent / "explicit-legacy/integration.json").read_text())[
            "inputField"
        ]
        == "question"
    )


@pytest.mark.asyncio
async def test_veadk_task_column_overrides_local_mapper_and_preserves_raw_case(
    tmp_path,
):
    from types import SimpleNamespace

    from veadk.evolve import CaseInput, CaseRef

    # Read a selected value without building a model or invoking network I/O.
    adapter = VeadkAdapter(
        agent_factory=agent_factory,
        input_mapper=lambda case: case.data["question"],
        metadata_factory=metadata_factory,
        capture_trajectory=False,
    )
    seen = []

    class Sessions:
        async def get_session(self, **kw):
            return None

    class Runner:
        user_id = "user"
        app_name = "app"
        session_service = Sessions()

        async def run(self, **kw):
            seen.append(kw["messages"])
            return "reply"

    case = CaseInput(
        CaseRef("c", {"datasetId": "d", "versionId": "v"}, "i"),
        {
            "prompt": "chosen request",
            "question": "wrong local fallback",
            "reference_answer": "private label",
        },
    )
    # This models the SDK's execution-boundary construction, not a changed dataset row.
    data = {"caseRef": case.case_ref.to_dict(), "data": dict(case.data)}
    case = CaseInput.from_dict(data, target_input_field="prompt")
    ctx = SimpleNamespace(
        execution_id="attempt", case_dir=tmp_path, require_trajectory=False
    )
    result = await adapter.run(SimpleNamespace(runner=Runner(), tracer=None), case, ctx)
    assert result.output == "reply"
    assert seen == ["chosen request"]
    assert dict(case.data) == data["data"]
    assert case.input == "chosen request"


@pytest.mark.asyncio
async def test_legacy_request_keeps_original_input_mapper(tmp_path):
    from types import SimpleNamespace

    from veadk.evolve import CaseInput, CaseRef

    seen = []

    class Sessions:
        async def get_session(self, **kw):
            return None

    class Runner:
        user_id = "u"
        app_name = "a"
        session_service = Sessions()

        async def run(self, **kw):
            seen.append(kw["messages"])
            return "reply"

    adapter = VeadkAdapter(
        agent_factory=agent_factory,
        input_mapper=lambda case: "formatted:" + case.data["question"],
        metadata_factory=metadata_factory,
        capture_trajectory=False,
    )
    case = CaseInput(
        CaseRef("c", {"datasetId": "d", "versionId": "v"}, "i"), {"question": "legacy"}
    )
    await adapter.run(
        SimpleNamespace(runner=Runner(), tracer=None),
        case,
        SimpleNamespace(
            execution_id="attempt", case_dir=tmp_path, require_trajectory=False
        ),
    )
    assert seen == ["formatted:legacy"]


@pytest.mark.parametrize("value", [None, 12, False, {}, []])
@pytest.mark.asyncio
async def test_selected_nonstring_veadk_input_never_reaches_inference(tmp_path, value):
    from types import SimpleNamespace

    from veadk.evolve import CaseInput, CaseRef
    from veadk.evolve.errors import ConfigurationError

    calls = []

    class Runner:
        async def run(self, **kw):
            calls.append(kw)

    adapter = VeadkAdapter(
        agent_factory=agent_factory,
        input_mapper=lambda case: "unsafe fallback",
        metadata_factory=metadata_factory,
        capture_trajectory=False,
    )
    case = CaseInput(
        CaseRef("c", {"datasetId": "d", "versionId": "v"}, "i"),
        {"prompt": value},
        target_input_field="prompt",
    )
    with pytest.raises(ConfigurationError):
        await adapter.run(
            SimpleNamespace(runner=Runner()),
            case,
            SimpleNamespace(execution_id="a", case_dir=tmp_path),
        )
    assert calls == [] and not list(tmp_path.iterdir())
