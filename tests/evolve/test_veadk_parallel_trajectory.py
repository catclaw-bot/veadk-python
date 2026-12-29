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

import copy
import json
from pathlib import Path

import pytest

from veadk.evolve.errors import TrajectoryIncompleteError
from veadk.evolve.trajectory import AtifAgent, TrajectoryQuality, convert_otel_trace


def parallel_trace(identical_results=False):
    base = json.loads(
        (Path(__file__).parent / "fixtures/traces/python-otel.json").read_text()
    )[0]
    first = copy.deepcopy(base)
    first["attributes"] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.prompt.0.role": "user",
        "gen_ai.prompt.0.content": "Load both Skills.",
    }
    results = {
        "call-a": {"instructions": "alpha"},
        "call-b": {"instructions": "alpha" if identical_results else "beta"},
    }
    for i, call_id in enumerate(results):
        prefix = f"gen_ai.completion.{i}"
        first["attributes"].update(
            {
                prefix + ".role": "model",
                prefix + ".tool_calls.0.id": call_id,
                prefix + ".tool_calls.0.function.name": "load_skill",
                prefix + ".tool_calls.0.function.arguments": json.dumps(
                    {"skill_name": "demo"}
                ),
            }
        )
    second = copy.deepcopy(base)
    second["context"]["span_id"] = "0x" + "12" * 8
    second["parent_id"] = first["context"]["span_id"]
    second["attributes"] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.prompt.0.role": "user",
        "gen_ai.prompt.0.content": "Load both Skills.",
        "gen_ai.completion.0.role": "model",
        "gen_ai.completion.0.content": "Both loaded.",
    }
    tools = []
    for i, (call_id, result) in enumerate(results.items(), 1):
        for name in ["id", "function.name", "function.arguments"]:
            second["attributes"][f"gen_ai.prompt.{i}.tool_calls.0.{name}"] = first[
                "attributes"
            ][f"gen_ai.completion.{i - 1}.tool_calls.0.{name}"]
        second["attributes"][f"gen_ai.prompt.{i + 2}.role"] = "user"
        second["attributes"][f"gen_ai.prompt.{i + 2}.content"] = str(result)
        tool = copy.deepcopy(base)
        tool["context"]["span_id"] = "0x" + f"{20 + i:02x}" * 8
        tool["parent_id"] = first["context"]["span_id"]
        tool["attributes"] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "load_skill",
            "gen_ai.tool.output": json.dumps(
                {"id": call_id, "name": "load_skill", "response": result}
            ),
        }
        tools.append(tool)
    merged = copy.deepcopy(base)
    merged["context"]["span_id"] = "0x" + "31" * 8
    merged["parent_id"] = first["context"]["span_id"]
    merged["attributes"] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "(merged tools)",
        "gen_ai.tool.description": "(merged tools)",
        "gen_ai.tool.call.id": "adk-response-event",
        "gcp.vertex.agent.event_id": "adk-response-event",
    }
    return [first, *tools, merged, second]


@pytest.mark.parametrize("identical_results", [False, True])
def test_parallel_veadk_calls_keep_real_ids_and_do_not_treat_batch_span_as_a_call(
    identical_results,
):
    data = parallel_trace(identical_results)
    before = copy.deepcopy(data)
    result = convert_otel_trace(data, agent=AtifAgent("a", "1"), profile="veadk-v1")
    assert result.quality == TrajectoryQuality.COMPLETE
    assert data == before
    assert [step["source"] for step in result.trajectory["steps"]] == [
        "user",
        "agent",
        "agent",
        "agent",
    ]
    calls = [step for step in result.trajectory["steps"] if step.get("tool_calls")]
    assert [s["tool_calls"][0]["tool_call_id"] for s in calls] == ["call-a", "call-b"]
    assert [s["observation"]["results"][0]["source_call_id"] for s in calls] == [
        "call-a",
        "call-b",
    ]
    assert "adk-response-event" not in json.dumps(result.trajectory["steps"])


def test_batch_annotation_does_not_hide_missing_real_tool_observation():
    data = parallel_trace()
    data.pop(2)
    result = convert_otel_trace(data, agent=AtifAgent("a", "1"), profile="veadk-v1")
    assert result.quality == TrajectoryQuality.PARTIAL
    assert any(d.code == "ToolObservationMissing" for d in result.diagnostics)
    with pytest.raises(TrajectoryIncompleteError):
        result.as_evidence()


def test_unrecognised_tool_span_still_requires_real_correlation():
    data = parallel_trace()
    data[3]["attributes"].pop("gcp.vertex.agent.event_id")
    result = convert_otel_trace(data, agent=AtifAgent("a", "1"), profile="veadk-v1")
    assert result.quality == TrajectoryQuality.PARTIAL
    assert any(d.code == "ToolCorrelationMissing" for d in result.diagnostics)
