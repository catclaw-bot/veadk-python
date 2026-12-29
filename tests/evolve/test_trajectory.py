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

from veadk.evolve.errors import (
    AmbiguousTraceError,
    TrajectoryConversionError,
    TrajectoryIncompleteError,
)
from veadk.evolve.trajectory import (
    AtifAgent,
    TrajectoryQuality,
    convert_otel_file,
    convert_otel_trace,
    validate_atif,
)


@pytest.mark.parametrize(
    "name,format",
    [
        ("otlp.json", "otlp-json"),
        ("python-otel.json", "python-otel-json"),
        ("veadk-dump.json", "veadk-dump"),
    ],
)
def test_equivalent_exporters_reconstruct_observed_messages(name, format):
    path = Path(__file__).parent / "fixtures/traces" / name
    result = convert_otel_file(
        path, agent=AtifAgent("my-agent", "1.0.0"), input_format=format
    )
    assert result.quality == TrajectoryQuality.COMPLETE
    assert validate_atif(result.trajectory).valid
    assert [step["message"] for step in result.trajectory["steps"]] == [
        "你好",
        "您好！",
    ]
    assert result.trajectory["steps"][1]["metrics"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
    }


def sample():
    return json.loads(
        (Path(__file__).parent / "fixtures/traces/python-otel.json").read_text()
    )


def test_multiple_traces_require_explicit_selection_and_input_is_not_modified():
    data = sample()
    other = copy.deepcopy(data[0])
    other["context"]["trace_id"] = "0x" + "ab" * 16
    data.append(other)
    original = copy.deepcopy(data)
    with pytest.raises(AmbiguousTraceError):
        convert_otel_trace(data, agent=AtifAgent("a", "1"))
    result = convert_otel_trace(data, agent=AtifAgent("a", "1"), trace_id="ab" * 16)
    assert result.source_span_count == 2 and result.selected_span_count == 1
    assert data == original


def test_tool_result_with_earlier_timestamp_uses_real_call_id_not_order():
    data = sample()
    attrs = data[0]["attributes"]
    attrs["gen_ai.output.messages"] = json.dumps(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-real",
                        "function": {"name": "lookup", "arguments": '{"key":"x"}'},
                    }
                ],
            }
        ]
    )
    tool = copy.deepcopy(data[0])
    tool["context"]["span_id"] = "0x" + "cc" * 8
    tool["start_time"] = "2026-12-05T23:59:59.999999999Z"
    tool["attributes"] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.call.id": "call-real",
        "gen_ai.tool.call.result": "found",
    }
    result = convert_otel_trace([tool, data[0]], agent=AtifAgent("a", "1"))
    assert result.quality == TrajectoryQuality.COMPLETE
    assert result.trajectory["steps"][1]["observation"]["results"] == [
        {"source_call_id": "call-real", "content": "found"}
    ]
    tool["attributes"].pop("gen_ai.tool.call.id")
    partial = convert_otel_trace([tool, data[0]], agent=AtifAgent("a", "1"))
    assert partial.quality == TrajectoryQuality.PARTIAL
    with pytest.raises(TrajectoryIncompleteError):
        partial.as_evidence()


def test_known_source_loss_and_timing_only_never_claim_complete():
    result = convert_otel_trace(
        sample(), agent=AtifAgent("a", "1"), source_complete=False
    )
    assert result.quality == TrajectoryQuality.PARTIAL
    assert result.source_completeness == "Partial"
    data = sample()
    data[0]["attributes"] = {"http.method": "GET"}
    result = convert_otel_trace(data, agent=AtifAgent("a", "1"))
    assert result.quality == TrajectoryQuality.INSUFFICIENT
    assert result.trajectory is None


@pytest.mark.parametrize("encoding", ["python-otel-jsonl", "python-otel-json-sequence"])
def test_python_json_streams_are_strict_and_output_is_no_clobber(tmp_path, encoding):
    source = tmp_path / "trace.json"
    source.write_text(
        json.dumps(sample()[0], indent=None if encoding.endswith("jsonl") else 2) + "\n"
    )
    output = tmp_path / "out.atif.json"
    converted = convert_otel_file(
        source, agent=AtifAgent("a", "1"), input_format=encoding, output_path=output
    )
    assert converted.quality == TrajectoryQuality.COMPLETE
    assert converted.trajectory["extra"]["source_digest"] == converted.source_digest
    with pytest.raises(FileExistsError):
        convert_otel_file(
            source, agent=AtifAgent("a", "1"), input_format=encoding, output_path=output
        )
    source.write_text(source.read_text()[:-4])
    with pytest.raises(TrajectoryConversionError):
        convert_otel_file(source, agent=AtifAgent("a", "1"), input_format=encoding)


def test_dropped_spans_nonfinite_values_and_parent_loss_are_not_complete():
    data = sample()
    data[0]["dropped_attributes"] = 1
    result = convert_otel_trace(data, agent=AtifAgent("a", "1"))
    assert result.quality == TrajectoryQuality.PARTIAL
    data = sample()
    data[0]["parent_id"] = "0x" + "aa" * 8
    assert (
        convert_otel_trace(data, agent=AtifAgent("a", "1")).quality
        == TrajectoryQuality.PARTIAL
    )
    data[0]["attributes"]["invalid"] = float("nan")
    with pytest.raises(TrajectoryConversionError):
        convert_otel_trace(data, agent=AtifAgent("a", "1"))


def test_genai_structured_parts_preserve_calls_results_and_text():
    data = sample()
    first = data[0]
    first["attributes"]["gen_ai.input.messages"] = [
        {"role": "user", "parts": [{"type": "text", "content": "weather?"}]}
    ]
    first["attributes"]["gen_ai.output.messages"] = [
        {
            "role": "assistant",
            "parts": [
                {
                    "type": "tool_call",
                    "id": "actual-call",
                    "name": "weather",
                    "arguments": {"city": "Paris"},
                }
            ],
        }
    ]
    second = copy.deepcopy(first)
    second["context"]["span_id"] = "0x" + "ab" * 8
    second["parent_id"] = first["context"]["span_id"]
    second["attributes"]["gen_ai.input.messages"] = (
        first["attributes"]["gen_ai.input.messages"]
        + first["attributes"]["gen_ai.output.messages"]
        + [
            {
                "role": "tool",
                "parts": [
                    {
                        "type": "tool_call_response",
                        "id": "actual-call",
                        "result": "rainy",
                    }
                ],
            }
        ]
    )
    second["attributes"]["gen_ai.output.messages"] = [
        {"role": "assistant", "parts": [{"type": "text", "content": "rainy in Paris"}]}
    ]
    result = convert_otel_trace([second, first], agent=AtifAgent("a", "1"))
    assert result.quality == TrajectoryQuality.COMPLETE
    assert [s["message"] for s in result.trajectory["steps"]] == [
        "weather?",
        "",
        "rainy in Paris",
    ]
    assert result.trajectory["steps"][1]["observation"]["results"] == [
        {"source_call_id": "actual-call", "content": "rainy"}
    ]


def test_multiple_agents_or_unrelated_invocations_are_partial():
    data = sample()
    second = copy.deepcopy(data[0])
    second["context"]["span_id"] = "0x" + "cd" * 8
    result = convert_otel_trace([data[0], second], agent=AtifAgent("a", "1"))
    assert result.quality == TrajectoryQuality.PARTIAL
    data[0]["attributes"]["gen_ai.agent.name"] = "one"
    second["parent_id"] = data[0]["context"]["span_id"]
    second["attributes"]["gen_ai.agent.name"] = "two"
    result = convert_otel_trace([data[0], second], agent=AtifAgent("a", "1"))
    assert result.quality == TrajectoryQuality.PARTIAL


def test_initial_recorded_history_and_system_instructions_are_preserved():
    data = sample()
    attrs = data[0]["attributes"]
    attrs["gen_ai.system_instructions"] = [{"type": "text", "content": "be concise"}]
    attrs["gen_ai.input.messages"] = [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": "follow-up"},
    ]
    converted = convert_otel_trace(data, agent=AtifAgent("a", "1"))
    assert converted.quality == TrajectoryQuality.COMPLETE
    assert [(s["source"], s["message"]) for s in converted.trajectory["steps"]] == [
        ("system", "be concise"),
        ("user", "earlier question"),
        ("agent", "earlier answer"),
        ("user", "follow-up"),
        ("agent", "您好！"),
    ]
