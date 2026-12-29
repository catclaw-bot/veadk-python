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

"""Best-effort, bounded diagnostics captured before a failure fact becomes immutable.

Only exception text and stack locations are collected. Locals, source lines, exception
notes and request/response objects are deliberately excluded. Secrets are replaced
before byte limits are applied, including known environment/configuration values.
"""

import json
import os
import re
import traceback
from collections.abc import Mapping
from urllib.parse import quote, quote_plus

MAX_MESSAGE_BYTES = 4 * 1024
MAX_TRACEBACK_BYTES = 32 * 1024
MAX_ERROR_BYTES = 64 * 1024
SUMMARY = "Local execution could not complete; inspect private state."
_SENSITIVE_KEY = re.compile(
    r"(?i)(?:authorization|api[-_]?key|access[-_]?key(?:[-_]?id)?|secret(?:[-_]?key)?|"
    r"session[-_]?token|security[-_]?token|password|credential|(?:^|_)ak$|(?:^|_)sk$|token$)"
)
_AUTH = re.compile(
    r"(?i)\b(?:authorization|proxy-authorization)[\"']?\s*[:=]\s*[\"']?[^\r\n,}]+"
)
_VALUE = re.compile(
    r"(?i)(\b(?:api[-_]?key|access[-_]?key(?:[-_]?id)?|secret(?:[-_]?key)?|"
    r"session[-_]?token|security[-_]?token|password|credential|ak|sk|token)[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[a-z0-9._~+/=-]+")
_KEY_TOKEN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|AKIA[A-Z0-9]{12,}|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)\b"
)
_URL_CREDENTIAL = re.compile(r"(https?://)[^\s/@]+:[^\s/@]+@", re.I)
# Providers sometimes append entire request/response payloads to their exception text.
_BODY = re.compile(
    r"(?is)\b(?:request|response)[ _-]?(?:body|headers|payload)\s*[:=].*"
)


def sensitive_values(config=None):
    """Return only credential values; never serialize the environment or config."""
    values, seen = set(), set()

    def visit(mapping):
        if isinstance(mapping, Mapping) and id(mapping) not in seen:
            seen.add(id(mapping))
            for key, value in mapping.items():
                if (
                    isinstance(key, str)
                    and _SENSITIVE_KEY.search(key)
                    and isinstance(value, str)
                    and value
                ):
                    values.add(value)
                elif isinstance(value, Mapping):
                    visit(value)

    try:
        values.update(
            value
            for key, value in os.environ.items()
            if value and _SENSITIVE_KEY.search(key)
        )
        visit(config)
    except BaseException:
        pass  # Diagnostic discovery must never mask an execution failure.
    return values


def private_values(data):
    """Exclude known Case strings from exception text as well as from stack locals."""
    values, seen = set(), set()

    def visit(value):
        if isinstance(value, str):
            if value:
                values.add(value)
        elif isinstance(value, (Mapping, list, tuple)) and id(value) not in seen:
            seen.add(id(value))
            for item in value.values() if isinstance(value, Mapping) else value:
                visit(item)

    try:
        visit(data)
    except BaseException:
        pass
    return values


def _sanitize(text, secrets):
    # Handle lone surrogates safely; no malformed Unicode can enter the wire fact.
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    variants = {
        form
        for value in secrets
        for form in (value, quote(value, safe=""), quote_plus(value))
    }
    for value in sorted(variants, key=len, reverse=True):
        text = text.replace(value, "[REDACTED]")
    text = _AUTH.sub("Authorization: [REDACTED]", text)
    text = _VALUE.sub(r"\1[REDACTED]", text)
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _KEY_TOKEN.sub("[REDACTED]", text)
    text = _URL_CREDENTIAL.sub(r"\1[REDACTED]@", text)
    return _BODY.sub("payload: [REDACTED]", text)


def _limit(text, size):
    raw = text.encode("utf-8")
    return raw[:size].decode("utf-8", errors="ignore"), len(raw) > size


def _stack(error):
    captured = traceback.TracebackException.from_exception(
        error, capture_locals=False, lookup_lines=False
    )
    pending = [captured]
    while pending:
        current = pending.pop()
        # Preserve frames and cause/context relationships, excluding literal source or notes.
        current.stack = traceback.StackSummary.from_list(
            [
                traceback.FrameSummary(
                    frame.filename, frame.lineno, frame.name, lookup_line=False, line=""
                )
                for frame in current.stack
            ]
        )
        current.__notes__ = None
        pending.extend(
            item
            for item in (current.__cause__, current.__context__)
            if item is not None
        )
        pending.extend(current.exceptions or [])
    return "".join(captured.format(chain=True))


def _attribute(error, name):
    try:
        return getattr(error, name, None)
    except BaseException:
        return None


def _bounded_details(details, secrets):
    if (
        not isinstance(details, dict)
        or type(details.get("exceptionType")) is not str
        or type(details.get("message")) is not str
    ):
        return None
    result = {}
    truncated = details.get("truncated") is True
    for field, limit in (
        ("exceptionType", 1024),
        ("message", MAX_MESSAGE_BYTES),
        ("traceback", MAX_TRACEBACK_BYTES),
        ("requestId", 1024),
        ("traceId", 1024),
    ):
        if type(details.get(field)) is str:
            result[field], cut = _limit(_sanitize(details[field], secrets), limit)
            truncated |= cut
    if not result["exceptionType"].strip():
        return None
    status = details.get("statusCode")
    if type(status) is int and 100 <= status <= 599:
        result["statusCode"] = status
    if truncated:
        result["truncated"] = True
    return result


def capture_error_details(error, *, secrets=()):
    """Return sanitized JSON data, or None if diagnostics themselves fail.

    The raised exception is the primary type. Its cause/context remain stack
    information rather than being incorrectly promoted to the failure reason.
    """
    try:
        secrets = sensitive_values() | set(secrets)
        exception_type = f"{type(error).__module__}.{type(error).__qualname__}"
        message, cut_message = _limit(_sanitize(str(error), secrets), MAX_MESSAGE_BYTES)
        stack, cut_stack = _limit(
            _sanitize(_stack(error), secrets), MAX_TRACEBACK_BYTES
        )
        exception_type, cut_type = _limit(_sanitize(exception_type, secrets), 1024)
        details = {
            "exceptionType": exception_type,
            "message": message,
            "traceback": stack,
        }
        truncated = cut_message or cut_stack or cut_type
        for attribute, field in (("request_id", "requestId"), ("trace_id", "traceId")):
            value = _attribute(error, attribute)
            if type(value) is str and value:
                details[field], cut = _limit(_sanitize(value, secrets), 1024)
                truncated |= cut
        status = _attribute(error, "status_code")
        if type(status) is int and 100 <= status <= 599:
            details["statusCode"] = status
        if truncated:
            details["truncated"] = True
        return details
    except BaseException:
        return None


def execution_error(error, *, secrets=()):
    """Create a bounded failure once; callers persist and replay it unchanged."""
    result = {"code": "SDKExecutionError", "message": SUMMARY}
    from .retry import normalize_failure_info

    try:
        info = normalize_failure_info(_attribute(error, "rollout_failure_info"))
    except BaseException:
        info = None
    if info is not None:
        result["failureInfo"] = info
    try:
        known_secrets = sensitive_values() | set(secrets)
        code = _attribute(error, "code")
        if (
            type(code) is str
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,127}", code)
            and _sanitize(code, known_secrets) == code
        ):
            result["code"] = code
        original = _attribute(error, "execution_details")
        # AdapterHost has already captured the child stack. Do not replace it with the wrapper stack.
        if _attribute(error, "diagnostics_captured") is True:
            details = _bounded_details(original, known_secrets)
        else:
            details = capture_error_details(error, secrets=known_secrets)
        if details is not None:
            result["details"] = details

            def size():
                # Match Go's compact UTF-8 JSON, which escapes these two Unicode separators.
                return len(
                    json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                    .replace("\u2028", "\\u2028")
                    .replace("\u2029", "\\u2029")
                    .encode("utf-8")
                )

            while size() > MAX_ERROR_BYTES:
                details["truncated"] = True
                # JSON control-character escaping can exceed the raw UTF-8 byte caps.
                field = "traceback" if details.get("traceback") else "message"
                if not details.get(field):
                    result.pop("details")
                    break
                details[field], _ = _limit(
                    details[field], len(details[field].encode("utf-8")) // 2
                )
    except BaseException:
        result.pop("details", None)
    return result
