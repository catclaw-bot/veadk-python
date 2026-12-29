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

"""Bounded local OTel JSON conversion. No network, credentials or Runner required."""

from __future__ import annotations

import calendar
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator

from .._io import atomic_write, checked_file, digest, json_bytes, strict_json, thaw
from ..errors import (
    AmbiguousTraceError,
    TrajectoryConversionError,
    TrajectoryIncompleteError,
)
from ..models import EvidenceSource


class TrajectoryQuality(StrEnum):
    COMPLETE = "Complete"
    PARTIAL = "Partial"
    INSUFFICIENT = "Insufficient"


@dataclass(frozen=True)
class AtifAgent:
    name: str
    version: str
    model_name: str | None = None

    def __post_init__(self):
        if not self.name or not self.version:
            raise TrajectoryConversionError("AgentIdentityRequired")


@dataclass(frozen=True)
class TrajectoryBinding:
    run_id: str
    agent_task_id: str
    attempt_id: str
    case_id: str
    revision_id: str
    activation_id: str
    phase_record_id: str | None = None

    @classmethod
    def from_context(cls, ctx):
        return cls(
            ctx.run_id,
            ctx.agent_task_id,
            ctx.attempt_id,
            ctx.case_ref.case_id,
            ctx.target_ref.revision_id,
            ctx.activation_id,
            ctx.phase_record_id,
        )


@dataclass(frozen=True)
class ConversionLimits:
    max_input_bytes: int = 32 * 1024**2
    max_spans: int = 10000
    max_steps: int = 20000
    max_output_bytes: int = 64 * 1024**2
    max_json_depth: int = 64

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in asdict(self).values()):
            raise TrajectoryConversionError("InvalidConversionLimits")


@dataclass(frozen=True)
class ConversionDiagnostic:
    code: str
    severity: str = "WARNING"
    span_id: str | None = None
    path: str | None = None
    message: str = ""


@dataclass(frozen=True)
class AtifValidationResult:
    valid: bool
    issues: tuple[ConversionDiagnostic, ...] = ()


@dataclass(frozen=True)
class ConversionResult:
    trajectory: dict | None
    schema_valid: bool
    quality: TrajectoryQuality
    diagnostics: tuple[ConversionDiagnostic, ...]
    trace_id: str
    source_span_count: int
    selected_span_count: int
    used_span_count: int
    ignored_span_count: int
    converter_version: str = "evolve-otel-to-atif/1"
    profile: str = "auto"
    source_digest: str = ""
    source_completeness: str = "Unknown"
    output_path: Path | None = None

    def write_to(self, path, *, overwrite=False):
        if not self.schema_valid or self.trajectory is None:
            raise TrajectoryConversionError("NoValidATIF")
        path = Path(path).absolute()
        atomic_write(path, json_bytes(self.trajectory), overwrite=overwrite)
        return path

    def as_evidence(self, *, require_complete=True):
        if not self.schema_valid or self.trajectory is None:
            raise TrajectoryConversionError("NoValidATIF")
        if require_complete and self.quality != TrajectoryQuality.COMPLETE:
            raise TrajectoryIncompleteError("TrajectoryNotComplete")
        if self.output_path is not None:
            return EvidenceSource.from_file(
                self.output_path,
                name="trajectory.atif.json",
                media_type="application/json",
            )
        return EvidenceSource.from_bytes(
            json_bytes(self.trajectory),
            name="trajectory.atif.json",
            media_type="application/json",
        )


_SCHEMA = strict_json(
    files("veadk.evolve").joinpath("contracts/atif.schema.json").read_bytes()
)
_VALIDATOR = Draft202012Validator(_SCHEMA)


def _depth(value, maximum):
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > maximum:
            raise TrajectoryConversionError("JSONDepthLimit")
        if isinstance(item, Mapping):
            pending.extend((part, depth + 1) for part in item.values())
        elif isinstance(item, (tuple, list)):
            pending.extend((part, depth + 1) for part in item)


def validate_atif(value, *, limits=None):
    limits = limits or ConversionLimits()
    try:
        if isinstance(value, (str, Path)):
            value = strict_json(
                checked_file(Path(value), limit=limits.max_output_bytes)
            )
        value = thaw(value)
        _depth(value, limits.max_json_depth)
        if len(json_bytes(value)) > limits.max_output_bytes:
            raise TrajectoryConversionError("ATIFByteLimit")
        issues = [
            ConversionDiagnostic(
                "ATIFSchemaInvalid", "ERROR", path="/" + "/".join(map(str, error.path))
            )
            for error in _VALIDATOR.iter_errors(value)
        ]
        if issues:
            return AtifValidationResult(False, tuple(issues[:100]))
        calls = set()
        for index, step in enumerate(value["steps"], 1):
            if step["step_id"] != index:
                issues.append(ConversionDiagnostic("NonContiguousStepIds", "ERROR"))
            if step.get("llm_call_count") == 0 and (
                step.get("metrics") is not None
                or step.get("reasoning_content") is not None
            ):
                issues.append(
                    ConversionDiagnostic("DeterministicStepHasLLMMetrics", "ERROR")
                )
            for call in step.get("tool_calls") or []:
                call_id = call["tool_call_id"]
                if not call_id or call_id in calls or not call["function_name"]:
                    issues.append(
                        ConversionDiagnostic("ToolCallIdentityInvalid", "ERROR")
                    )
                calls.add(call_id)
            for result in (step.get("observation") or {}).get("results", []):
                if (
                    result.get("source_call_id") is not None
                    and result["source_call_id"] not in calls
                ):
                    issues.append(ConversionDiagnostic("ToolReferenceMissing", "ERROR"))
        return AtifValidationResult(not issues, tuple(issues))
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RecursionError,
        TrajectoryConversionError,
    ):
        return AtifValidationResult(
            False, (ConversionDiagnostic("InvalidATIFInput", "ERROR"),)
        )


def _id(value, bits, *, integer=False, optional=False):
    if value is None or value == "" or value == 0:
        if optional:
            return ""
        raise TrajectoryConversionError("MissingSpanIdentity")
    if integer:
        if type(value) is not int or not 0 < value < 2**bits:
            raise TrajectoryConversionError("InvalidIntegerSpanIdentity")
        return f"{value:0{bits // 4}x}"
    if not isinstance(value, str):
        raise TrajectoryConversionError("InvalidHexSpanIdentity")
    value = value.removeprefix("0x").lower()
    if (
        not re.fullmatch(r"[a-f0-9]{" + str(bits // 4) + r"}", value)
        or int(value, 16) == 0
    ):
        if optional and value == "0" * (bits // 4):
            return ""
        raise TrajectoryConversionError("InvalidHexSpanIdentity")
    return value


def _time(value, python=False):
    if python:
        if not isinstance(value, str):
            raise TrajectoryConversionError("InvalidPythonTimestamp")
        match = re.fullmatch(r"(.{19})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})", value)
        if not match:
            raise TrajectoryConversionError("InvalidPythonTimestamp")
        base = datetime.fromisoformat(
            match[1] + match[3].replace("Z", "+00:00")
        ).astimezone(timezone.utc)
        return calendar.timegm(base.timetuple()) * 10**9 + int(
            (match[2] or "").ljust(9, "0")
        )
    if type(value) is int:
        result = value
    elif isinstance(value, str) and value.isdecimal():
        result = int(value)
    else:
        raise TrajectoryConversionError("InvalidNanosecondTimestamp")
    if result <= 0:
        raise TrajectoryConversionError("InvalidNanosecondTimestamp")
    return result


def _any_value(value):
    if not isinstance(value, dict) or len(value) != 1:
        raise TrajectoryConversionError("InvalidOTLPAttribute")
    key, item = next(iter(value.items()))
    if key == "intValue":
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise TrajectoryConversionError("InvalidOTLPInteger")
        return int(item)
    if key == "arrayValue":
        return [_any_value(part) for part in item.get("values", [])]
    if key == "kvlistValue":
        return _attributes(item.get("values", []))
    if key not in {"stringValue", "doubleValue", "boolValue", "bytesValue"}:
        raise TrajectoryConversionError("UnsupportedOTLPAttribute")
    return item


def _attributes(value):
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, list):
        raise TrajectoryConversionError("InvalidSpanAttributes")
    output = {}
    for item in value:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("key"), str)
            or item["key"] in output
        ):
            raise TrajectoryConversionError("DuplicateOrInvalidAttribute")
        output[item["key"]] = _any_value(item["value"])
    return output


def _normalise(data, input_format, limits):
    raw = []
    if isinstance(data, Mapping) and "resourceSpans" in data:
        if input_format not in {"auto", "otlp-json"}:
            raise TrajectoryConversionError("InputFormatMismatch")
        input_format = "otlp-json"
        for resource in data["resourceSpans"]:
            for scope in resource.get("scopeSpans", []):
                raw.extend(scope.get("spans", []))
    else:
        raw = [data] if isinstance(data, Mapping) else list(data)
        if not raw:
            raise TrajectoryConversionError("EmptyTrace")
        if input_format == "auto":
            if "context" in raw[0]:
                input_format = "python-otel-json"
            elif "traceId" in raw[0]:
                input_format = "otlp-json"
            elif type(raw[0].get("trace_id")) is int:
                input_format = "veadk-dump"
            else:
                raise TrajectoryConversionError("UnknownTraceFormat")
    if len(raw) > limits.max_spans:
        raise TrajectoryConversionError("SpanLimit")
    python = input_format in {
        "python-otel-json",
        "python-otel-jsonl",
        "python-otel-json-sequence",
    }
    if not python and input_format not in {"otlp-json", "veadk-dump"}:
        raise TrajectoryConversionError("UnknownTraceFormat")
    spans = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise TrajectoryConversionError("SpanMustBeObject")
        ids = item.get("context", {}) if python else item
        veadk = input_format == "veadk-dump"
        trace = ids.get("trace_id") if python or veadk else item.get("traceId")
        span_id = ids.get("span_id") if python or veadk else item.get("spanId")
        parent = (
            item.get("parent_id")
            if python
            else item.get("parent_span_id")
            if veadk
            else item.get("parentSpanId")
        )
        spans.append(
            {
                "id": _id(span_id, 64, integer=veadk),
                "trace": _id(trace, 128, integer=veadk),
                "parent": _id(parent, 64, integer=veadk, optional=True),
                "start": _time(
                    item.get("start_time")
                    if python or veadk
                    else item.get("startTimeUnixNano"),
                    python,
                ),
                "end": _time(
                    item.get("end_time")
                    if python or veadk
                    else item.get("endTimeUnixNano"),
                    python,
                ),
                "name": item.get("name", ""),
                "attrs": _attributes(item.get("attributes", {})),
                "events": item.get("events", []),
                "known_loss": any(
                    item.get(key, 0)
                    for key in (
                        "droppedAttributesCount",
                        "droppedEventsCount",
                        "droppedLinksCount",
                        "dropped_attributes_count",
                        "dropped_events_count",
                        "dropped_links_count",
                        "dropped_attributes",
                        "dropped_events",
                        "dropped_links",
                    )
                ),
            }
        )
    return spans


def convert_otel_trace(
    data,
    *,
    agent,
    input_format="auto",
    profile="auto",
    trace_id=None,
    root_span_id=None,
    binding=None,
    source_complete=None,
    limits=None,
):
    limits = limits or ConversionLimits()
    try:
        if not isinstance(data, (Mapping, list, tuple)):
            raise TrajectoryConversionError("TraceMustBeObjectOrArray")
        data = thaw(data)
        _depth(data, limits.max_json_depth)
        raw = json_bytes(data)
    except (ValueError, TypeError, RecursionError) as exc:
        raise TrajectoryConversionError("InvalidTraceJSONValue") from exc
    if len(raw) > limits.max_input_bytes:
        raise TrajectoryConversionError("TraceByteLimit")
    try:
        spans = _normalise(data, input_format, limits)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise TrajectoryConversionError("InvalidTraceStructure") from exc
    available = {span["trace"] for span in spans}
    if trace_id is None:
        if len(available) != 1:
            raise AmbiguousTraceError("SelectOneTraceId")
        trace_id = next(iter(available))
    else:
        trace_id = _id(trace_id, 128)
    selected = [span for span in spans if span["trace"] == trace_id]
    if not selected:
        raise TrajectoryConversionError("TraceNotFound")
    return _convert(
        selected,
        source_count=len(spans),
        agent=agent,
        trace_id=trace_id,
        root_span_id=root_span_id,
        binding=binding,
        source_complete=source_complete,
        limits=limits,
        profile=profile,
        source_digest=digest(raw),
    )


def _decode(value):
    if isinstance(value, str):
        try:
            return strict_json(value)
        except (ValueError, RecursionError):
            pass
    return value


def _messages(value, role):
    value = _decode(value)
    if isinstance(value, str):
        return [{"role": role, "content": value}]
    if isinstance(value, list):
        return [message for item in value for message in _messages(item, role)]
    if not isinstance(value, dict):
        return []
    for name in ("messages", "contents", "request", "response"):
        if name in value:
            return _messages(value[name], role)
    if "choices" in value:
        return [
            message
            for item in value["choices"]
            for message in _messages(item.get("message"), "assistant")
        ]
    if "candidates" in value:
        return [
            message
            for item in value["candidates"]
            for message in _messages(item.get("content"), "assistant")
        ]
    if isinstance(value.get("content"), dict):
        return _messages(value["content"], role)
    if not {"content", "parts", "tool_calls"}.intersection(value):
        return []
    value = dict(value)
    value["role"] = {"model": "assistant", "agent": "assistant"}.get(
        value.get("role", role), value.get("role", role)
    )
    return [value]


def _indexed_messages(attrs, prefix, tool_results=None):
    messages = {}
    tool_calls = {}
    for name, value in attrs.items():
        match = re.fullmatch(
            re.escape(prefix) + r"\.(\d+)\.(?:message\.)?(role|content)", name
        )
        if match:
            messages.setdefault(int(match[1]), {})[match[2]] = value
        match = re.fullmatch(
            re.escape(prefix)
            + r"\.(\d+)\.(?:message\.)?tool_calls\.(\d+)\.(id|type|function.name|function.arguments)",
            name,
        )
        if match:
            index, call_index, field = int(match[1]), int(match[2]), match[3]
            messages.setdefault(index, {})
            call = tool_calls.setdefault(index, {}).setdefault(call_index, {})
            if field.startswith("function."):
                call.setdefault("function", {})[field.split(".", 1)[1]] = value
            else:
                call[field] = value
    decoded = []
    for index in sorted(messages):
        message = messages[index]
        if index in tool_calls:
            message["tool_calls"] = [
                tool_calls[index][key] for key in sorted(tool_calls[index])
            ]
            message.setdefault("role", "assistant")
        decoded.append(message)
    result, index = [], 0
    while index < len(decoded):
        message = decoded[index]
        # veADK flattens FunctionResponse parts to user + str(response), including
        # parallel calls with identical results. Recover only a complete batch:
        # every declared ID must have an observed result, and the exact response
        # multiset must match. IDs come from tool spans, never name/time/order.
        pending = []
        if tool_results and message.get("role") == "user":
            for prior in reversed(result):
                if prior.get("role") not in {
                    "assistant",
                    "model",
                    "agent",
                } or not prior.get("tool_calls"):
                    break
                pending[0:0] = prior["tool_calls"]
        ids = [call.get("id") for call in pending]
        batch = decoded[index : index + len(ids)]
        if (
            ids
            and len(set(ids)) == len(ids)
            and all(call_id in tool_results for call_id in ids)
            and len(batch) == len(ids)
            and all(
                item.get("role") == "user" and isinstance(item.get("content"), str)
                for item in batch
            )
            and Counter(item["content"] for item in batch)
            == Counter(str(tool_results[key]) for key in ids)
        ):
            result.extend(
                {
                    "role": "tool",
                    "tool_call_id": key,
                    "content": json_bytes(tool_results[key]).decode(),
                }
                for key in ids
            )
            index += len(ids)
            continue
        result.append(message)
        index += 1
    return result


def _convert(
    spans,
    *,
    source_count,
    agent,
    trace_id,
    root_span_id,
    binding,
    source_complete,
    limits,
    profile,
    source_digest,
):
    if profile not in {"auto", "otel-genai-v1", "veadk-v1", "openinference-v1"}:
        raise TrajectoryConversionError("UnknownSemanticProfile")
    if source_complete is not None and type(source_complete) is not bool:
        raise TrajectoryConversionError("InvalidSourceCompleteness")
    diagnostics, diagnostic_keys = [], set()

    def warn(code, span=None):
        key = (code, span and span["id"])
        if key not in diagnostic_keys:
            diagnostic_keys.add(key)
            diagnostics.append(ConversionDiagnostic(code, span_id=key[1]))

    indexed = {}
    for span in spans:
        if span["id"] in indexed and indexed[span["id"]] != span:
            raise TrajectoryConversionError("SpanIdentityConflict")
        indexed[span["id"]] = span
    if root_span_id is not None:
        root_span_id = _id(root_span_id, 64)
        if root_span_id not in indexed:
            raise TrajectoryConversionError("RootSpanNotFound")
        selected = {root_span_id}
        while True:
            expanded = selected | {
                item["id"] for item in indexed.values() if item["parent"] in selected
            }
            if expanded == selected:
                break
            selected = expanded
        indexed = {key: value for key, value in indexed.items() if key in selected}
    for span in indexed.values():
        if span.get("known_loss"):
            warn("SourceSpanDataDropped", span)
        if span["end"] < span["start"]:
            warn("SpanEndBeforeStart", span)
        if (
            span["parent"]
            and span["parent"] not in indexed
            and span["id"] != root_span_id
        ):
            warn("SpanParentMissing", span)
    # Parents precede descendants; timestamps only break ties between unrelated nodes.
    remaining, ordered, emitted = dict(indexed), [], set()
    while remaining:
        ready = sorted(
            (
                s
                for s in remaining.values()
                if s["parent"] not in indexed or s["parent"] in emitted
            ),
            key=lambda s: (s["start"], s["id"]),
        )
        if not ready:
            warn("SpanParentCycle")
            ordered.extend(
                sorted(remaining.values(), key=lambda s: (s["start"], s["id"]))
            )
            break
        for span in ready:
            ordered.append(span)
            emitted.add(span["id"])
            remaining.pop(span["id"])

    veadk_results = {}
    agent_names = {span["attrs"].get("gen_ai.agent.name") for span in ordered} - {
        None,
        "",
    }
    if len(agent_names) > 1:
        warn("MultipleAgentsUnsupported")
    invocation_roots = set()
    for span in ordered:
        if (
            span["attrs"].get("gen_ai.operation.name")
            in {"chat", "generate_content", "text_completion"}
            or span["attrs"].get("openinference.span.kind") == "LLM"
        ):
            ancestor, visited = span, set()
            while ancestor["parent"] in indexed and ancestor["id"] not in visited:
                visited.add(ancestor["id"])
                ancestor = indexed[ancestor["parent"]]
            invocation_roots.add(ancestor["id"])
        value = _decode(span["attrs"].get("gen_ai.tool.output"))
        if (
            isinstance(value, dict)
            and isinstance(value.get("id"), str)
            and "response" in value
        ):
            if (
                value["id"] in veadk_results
                and veadk_results[value["id"]] != value["response"]
            ):
                warn("ToolResultConflict", span)
            veadk_results[value["id"]] = value["response"]
    if len(invocation_roots) > 1:
        warn("MultipleInvocationRoots")

    def body(span, output):
        attrs = span["attrs"]
        keys = (
            (
                "gen_ai.output.messages",
                "gen_ai.output",
                "gcp.vertex.agent.llm_response",
                "llm.output_messages",
                "output.value",
            )
            if output
            else (
                "gen_ai.input.messages",
                "gen_ai.input",
                "gcp.vertex.agent.llm_request",
                "llm.input_messages",
                "input.value",
            )
        )
        if profile == "openinference-v1":
            keys = tuple(
                key for key in keys if key.startswith(("llm.", "input.", "output."))
            )
        elif profile == "otel-genai-v1":
            keys = tuple(key for key in keys if key.startswith("gen_ai."))
        candidates = [
            _messages(attrs[key], "assistant" if output else "user")
            for key in keys
            if key in attrs
        ]
        candidates = [candidate for candidate in candidates if candidate]
        prefixes = ["llm.output_messages" if output else "llm.input_messages"]
        if profile != "openinference-v1":
            prefixes.append("gen_ai.completion" if output else "gen_ai.prompt")
        for prefix in prefixes:
            indexed_messages = _indexed_messages(attrs, prefix, veadk_results)
            if indexed_messages:
                candidates.append(
                    _messages(indexed_messages, "assistant" if output else "user")
                )
        events = []
        for event in span["events"]:
            name = (
                event.get("name", "").removeprefix("gen_ai.").removesuffix(".message")
            )
            if name not in ({"assistant"} if output else {"user", "system"}):
                continue
            event_attrs = _attributes(event.get("attributes", {}))
            if "content" in event_attrs:
                events.append({"role": name, "content": event_attrs["content"]})
        if events and not candidates:
            candidates.append(events)
        if len(candidates) > 1 and any(
            candidate != candidates[0] for candidate in candidates[1:]
        ):
            warn("SemanticBodyConflict", span)
        result = candidates[0] if candidates else []
        if not output and "gen_ai.system_instructions" in attrs:
            instructions = _messages(attrs["gen_ai.system_instructions"], "system")
            result = [item for item in instructions if item not in result] + result
        return result

    def content(message, span):
        value = message.get("content", message.get("parts", ""))
        decoded = _decode(value)
        if isinstance(decoded, list):
            value = decoded
        if isinstance(value, str):
            return value
        if value is None:
            return ""
        if isinstance(value, list):
            text = []
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    text.append(item["text"])
                elif (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("content"), str)
                ):
                    text.append(item["content"])
                elif isinstance(item, dict) and (
                    "functionCall" in item or "functionResponse" in item
                ):
                    continue
                elif isinstance(item, dict) and item.get("type") in {
                    "tool_call",
                    "tool_call_response",
                }:
                    continue
                else:
                    warn("UnsupportedMultimodalContent", span)
            return "\n".join(text)
        warn("UnsupportedMessageContent", span)
        return ""

    def calls(message, span):
        values = message.get("tool_calls") or []
        if not isinstance(values, list):
            warn("ToolCallPayloadInvalid", span)
            values = []
        values = list(values)
        for item in (
            message.get("parts", []) if isinstance(message.get("parts"), list) else []
        ):
            if isinstance(item, dict) and "functionCall" in item:
                call = item["functionCall"]
                values.append(
                    {
                        "id": call.get("id"),
                        "function": {
                            "name": call.get("name"),
                            "arguments": call.get("args", {}),
                        },
                    }
                )
            elif isinstance(item, dict) and item.get("type") == "tool_call":
                values.append(
                    {
                        "id": item.get("id"),
                        "function": {
                            "name": item.get("name"),
                            "arguments": item.get("arguments"),
                        },
                    }
                )
        output = []
        for call in values:
            if not isinstance(call, dict):
                warn("ToolCallPayloadInvalid", span)
                continue
            function = call.get("function", call)
            if not isinstance(function, dict):
                warn("ToolCallPayloadInvalid", span)
                continue
            call_id = call.get("id", call.get("tool_call_id"))
            name = function.get("name", function.get("function_name"))
            arguments = _decode(function.get("arguments", function.get("args", {})))
            if (
                not isinstance(call_id, str)
                or not call_id
                or not isinstance(name, str)
                or not name
                or not isinstance(arguments, dict)
            ):
                warn("ToolCallIdentityOrArgumentsMissing", span)
                continue
            output.append(
                {"tool_call_id": call_id, "function_name": name, "arguments": arguments}
            )
        return output

    steps, call_owners, observed, used, tool_messages, tool_spans = (
        [],
        {},
        {},
        set(),
        [],
        [],
    )
    history = []

    def add(role, text, span):
        if len(steps) >= limits.max_steps:
            raise TrajectoryConversionError("StepLimit")
        timestamp = datetime.fromtimestamp(
            span["start"] // 10**9, timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%S")
        step = {
            "step_id": len(steps) + 1,
            "source": role,
            "message": text,
            "timestamp": timestamp + f".{span['start'] % 10**9:09d}Z",
            "extra": {"span_id": span["id"], "parent_span_id": span["parent"]},
        }
        steps.append(step)
        return step

    def register_calls(step, message, span):
        accepted = []
        for call in calls(message, span):
            if call["tool_call_id"] in call_owners:
                warn("ToolCallIdConflict", span)
                continue
            call_owners[call["tool_call_id"]] = step
            accepted.append(call)
        if accepted:
            step["tool_calls"] = accepted

    ignored = 0
    for span in ordered:
        attrs = span["attrs"]
        operation, kind = (
            attrs.get("gen_ai.operation.name"),
            attrs.get("openinference.span.kind"),
        )
        if operation == "execute_tool" or kind == "TOOL":
            tool_spans.append(span)
            continue
        if operation in {"invoke_agent", "invoke_workflow"} or attrs.get(
            "gen_ai.span.kind"
        ) in {
            "agent",
            "workflow",
        }:
            used.add(span["id"])
            continue
        incoming, outgoing = body(span, False), body(span, True)
        llm = (
            operation in {"chat", "generate_content", "text_completion"}
            or kind == "LLM"
            or bool(incoming or outgoing)
        )
        if not llm:
            ignored += 1
            continue
        used.add(span["id"])
        if not incoming:
            warn("LLMInputMissing", span)
        if not outgoing:
            warn("LLMOutputMissing", span)
            continue
        keys = [json_bytes(message) for message in incoming]
        common = 0
        while common < min(len(keys), len(history)) and keys[common] == history[common]:
            common += 1
        for message in incoming[common:]:
            role = message["role"]
            parts = (
                message.get("parts") if isinstance(message.get("parts"), list) else []
            )
            if role in {"user", "system"}:
                text = content(message, span)
                if text:
                    add(role, text, span)
            elif role == "assistant":
                if not history:
                    step = add("agent", content(message, span), span)
                    step["extra"]["recorded_in"] = "llm_input_history"
                    register_calls(step, message, span)
                else:
                    warn("HistoryReplayDifference", span)
            elif role in {"tool", "function"}:
                if not any(
                    isinstance(part, dict) and part.get("type") == "tool_call_response"
                    for part in parts
                ):
                    tool_messages.append(
                        (message.get("tool_call_id"), content(message, span), span)
                    )
            else:
                warn("UnknownInputRole", span)
            for part in parts:
                if isinstance(part, dict) and "functionResponse" in part:
                    result = part["functionResponse"]
                    tool_messages.append(
                        (result.get("id"), result.get("response"), span)
                    )
                elif (
                    isinstance(part, dict) and part.get("type") == "tool_call_response"
                ):
                    tool_messages.append((part.get("id"), part.get("result"), span))
        for message in outgoing:
            if message["role"] != "assistant":
                warn("UnexpectedOutputRole", span)
                continue
            step = add("agent", content(message, span), span)
            register_calls(step, message, span)
            model = attrs.get(
                "gen_ai.response.model",
                attrs.get("gen_ai.request.model", attrs.get("llm.model_name")),
            )
            if isinstance(model, str) and model:
                step["model_name"] = model
            metrics = {}
            for target, source in (
                ("prompt_tokens", "gen_ai.usage.input_tokens"),
                ("completion_tokens", "gen_ai.usage.output_tokens"),
            ):
                if source in attrs:
                    value = attrs[source]
                    if isinstance(value, str) and value.isdecimal():
                        value = int(value)
                    if type(value) is not int or value < 0:
                        warn("TokenMetricInvalid", span)
                    else:
                        metrics[target] = value
            if metrics:
                step["metrics"] = metrics
        history = keys + [json_bytes(message) for message in outgoing]

    def observe(call_id, value, span):
        if not isinstance(call_id, str) or call_id not in call_owners:
            warn("ToolCorrelationMissing", span)
            return
        if value is None:
            warn("ToolOutputMissing", span)
            return
        text = value if isinstance(value, str) else json_bytes(value).decode()
        if call_id in observed:
            if observed[call_id] != text:
                warn("ToolResultConflict", span)
            return
        observed[call_id] = text
        call_owners[call_id].setdefault("observation", {"results": []})[
            "results"
        ].append({"source_call_id": call_id, "content": text})
        used.add(span["id"])

    for span in tool_spans:
        attrs = span["attrs"]
        call_id = attrs.get("gen_ai.tool.call.id", attrs.get("tool_call_id"))
        # google-adk 2.14.1 trace_merged_tool_calls emits an annotation for its
        # response event, alongside the real per-call spans. Its event UUID is
        # not an LLM tool-call ID. Do not invent an extra required observation.
        if (
            profile in {"auto", "veadk-v1"}
            and attrs.get("gen_ai.tool.name")
            == attrs.get("gen_ai.tool.description")
            == "(merged tools)"
            and isinstance(call_id, str)
            and call_id
            and attrs.get("gcp.vertex.agent.event_id") == call_id
            and call_id not in call_owners
            and not any(
                key in attrs
                for key in (
                    "gen_ai.tool.call.result",
                    "gen_ai.tool.output",
                    "output.value",
                )
            )
        ):
            used.add(span["id"])
            continue
        value = attrs.get(
            "gen_ai.tool.call.result",
            attrs.get("gen_ai.tool.output", attrs.get("output.value")),
        )
        value = _decode(value)
        if isinstance(value, dict) and "response" in value and "id" in value:
            if call_id is not None and call_id != value["id"]:
                warn("ToolCallIdConflict", span)
                continue
            call_id, value = value["id"], value["response"]
        observe(call_id, value, span)
    for call_id, value, span in tool_messages:
        observe(call_id, value, span)
    for call_id in call_owners:
        if call_id not in observed:
            warn("ToolObservationMissing")
    if source_complete is False:
        warn("SourceKnownIncomplete")
    trajectory = None
    valid = False
    if any(step["source"] == "agent" for step in steps):
        completeness = (
            "Complete"
            if source_complete is True
            else "Partial"
            if source_complete is False
            else "Unknown"
        )
        extra = {
            "converter_version": "evolve-otel-to-atif/1",
            "source_digest": source_digest,
            "trace_id": trace_id,
            "root_span_id": root_span_id,
            "profile": profile,
            "source_completeness": completeness,
        }
        if binding is not None:
            extra["binding"] = asdict(binding)
        trajectory = {
            "schema_version": "ATIF-v1.7",
            "session_id": trace_id,
            "agent": {
                key: value for key, value in asdict(agent).items() if value is not None
            },
            "steps": steps,
            "extra": extra,
        }
        validation = validate_atif(trajectory, limits=limits)
        valid = validation.valid
        diagnostics.extend(validation.issues)
    else:
        warn("LLMBodyUnavailable")
    quality = (
        TrajectoryQuality.COMPLETE
        if valid and not diagnostics
        else TrajectoryQuality.PARTIAL
        if valid
        else TrajectoryQuality.INSUFFICIENT
    )
    if trajectory is not None:
        trajectory["extra"]["quality"] = quality.value
        trajectory["extra"]["diagnostic_codes"] = sorted(
            {item.code for item in diagnostics}
        )
        if len(json_bytes(trajectory)) > limits.max_output_bytes:
            raise TrajectoryConversionError("ATIFByteLimit")
    return ConversionResult(
        trajectory,
        valid,
        quality,
        tuple(diagnostics),
        trace_id,
        source_count,
        len(indexed),
        len(used),
        ignored,
        profile=profile,
        source_digest=source_digest,
        source_completeness="Complete"
        if source_complete is True
        else "Partial"
        if source_complete is False
        else "Unknown",
    )


def convert_otel_file(source, *, output_path=None, overwrite=False, **kwargs):
    source = Path(source)
    limits = kwargs.get("limits") or ConversionLimits()
    try:
        raw = checked_file(source, limit=limits.max_input_bytes)
        encoding = kwargs.get("input_format", "auto")
        text = raw.decode("utf-8-sig")
        if encoding == "python-otel-jsonl":
            data = []
            for line in text.splitlines():
                if line.strip():
                    if len(data) >= limits.max_spans:
                        raise TrajectoryConversionError("SpanLimit")
                    data.append(strict_json(line))
        elif encoding == "python-otel-json-sequence":
            decoder, offset, data = json.JSONDecoder(), 0, []
            while offset < len(text):
                offset = re.compile(r"\s*").match(text, offset).end()
                if offset == len(text):
                    break
                if len(data) >= limits.max_spans:
                    raise TrajectoryConversionError("SpanLimit")
                start = offset
                item, offset = decoder.raw_decode(text, offset)
                data.append(strict_json(text[start:offset]))
        else:
            data = strict_json(text)
        converted = convert_otel_trace(data, **kwargs)
    except (ValueError, UnicodeError, OSError, RecursionError) as exc:
        raise TrajectoryConversionError("InvalidOrIncompleteTraceJSON") from exc
    converted = replace(converted, source_digest=digest(raw))
    if converted.trajectory is not None:
        converted.trajectory["extra"]["source_digest"] = digest(raw)
    if output_path is not None:
        if Path(output_path).resolve() == source.resolve():
            raise TrajectoryConversionError("CannotOverwriteSourceTrace")
        target = converted.write_to(output_path, overwrite=overwrite)
        converted = replace(converted, output_path=target)
    return converted
