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

import asyncio
import copy
import json

import pytest

from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.diagnostics import (
    capture_error_details,
    execution_error,
    sensitive_values,
)
from veadk.evolve.errors import AdapterRunError, FactConflict, GatewayError
from veadk.evolve.persistence import LocalStateStore

from .helpers import TestAdapter
from .test_runtime import case, prepare


class ProviderAuthenticationError(Exception):
    request_id = "provider-request"
    trace_id = "provider-trace"
    status_code = 401


class DiagnosticAdapter(TestAdapter):
    __test__ = False

    async def build(self, ctx):
        self.fail_method = ctx.adapter_config.get("failMethod")
        if self.fail_method == "build":
            raise ProviderAuthenticationError("build rejected")
        return await super().build(ctx)

    async def run(self, agent, case, ctx):
        await super().run(agent, case, ctx)
        if self.fail_method:
            from veadk.evolve import AdapterResult

            return AdapterResult("output")
        try:
            raise ImportError("caught optional plugin")
        except ImportError:
            raise ProviderAuthenticationError(
                "Invalid credential for "
                + case.data["question"]
                + "; Authorization: Bearer fixture-secret"
            )

    async def collect_trajectory(self, ctx, result):
        if self.fail_method == "collect":
            raise ProviderAuthenticationError("collect rejected")
        return await super().collect_trajectory(ctx, result)

    async def close(self, agent):
        if self.fail_method == "close":
            raise ProviderAuthenticationError("close rejected")
        await super().close(agent)


def diagnostic_factory():
    return DiagnosticAdapter()


@pytest.mark.asyncio
async def test_child_failure_details_survive_lost_ack_and_reopen(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await executor.host.close()
    host = executor.host = AdapterHost(diagnostic_factory)
    await host.open()
    try:
        await prepare(execution)
        task = gateway.task(
            "Rollout", {"expectedTargetRef": target, "case": case("private-input-body")}
        )
        gateway.lose_terminal_ack = True
        fact = await executor.execute(task)
        assert fact["state"] == "FAILED"
        assert fact["error"]["code"] == "AdapterRunError"
        details = fact["error"].get("details")
        assert details is not None, "child exception details were discarded"
        assert details["exceptionType"].endswith(".ProviderAuthenticationError")
        assert "Invalid credential" in details["message"]
        assert "fixture-secret" not in json.dumps(fact)
        assert "private-input-body" not in json.dumps(fact["error"])
        assert "caught optional plugin" in details["traceback"]
        assert "ProviderAuthenticationError" in details["traceback"]
        assert details["requestId"] == "provider-request"
        assert details["traceId"] == "provider-trace"
        assert details["statusCode"] == 401
        reopened = LocalStateStore(workspace.root / ".rsi")
        assert reopened.pending_reports()[-1]["fact"] == fact
        executor.store = reopened
        gateway.session = "session-2"
        await executor.flush_reports()
        assert reopened.get("report/" + fact["reportId"])["fact"] == fact
        assert not reopened.pending_reports()
        assert (
            next((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")).read_text()
            == "called\n"
        )
        altered = copy.deepcopy(fact)
        altered["error"]["details"]["traceback"] += "changed"
        with pytest.raises(FactConflict):
            reopened.save_report(altered)
    finally:
        await host.close()


@pytest.mark.parametrize("method", ["build", "collect", "close"])
@pytest.mark.asyncio
async def test_child_errors_from_each_method_are_reported(execution, method):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await executor.host.close()
    host = executor.host = AdapterHost(diagnostic_factory)
    await host.open()
    try:
        task = gateway.task(
            "PrepareRun",
            {
                "targetRef": target,
                "workspaceSnapshot": first,
                "adapterConfig": {"failMethod": method},
            },
        )
        fact = await executor.execute(task)
        if method != "build":
            assert fact["state"] == "SUCCEEDED", fact
            task = gateway.task(
                "Rollout", {"expectedTargetRef": target, "case": case()}
            )
            if method == "close":
                gateway.allowed_finalize = "finalize"
                task = gateway.task("FinalizeRun", {}, identifier="finalize")
            fact = await executor.execute(task)
        assert fact["state"] == "FAILED", fact
        assert fact["error"]["details"]["exceptionType"].endswith(
            ".ProviderAuthenticationError"
        )
        assert fact["error"]["details"]["message"] == method + " rejected"
    finally:
        await host.close()


def test_diagnostics_redact_secrets_before_truncating_and_do_not_capture_source(
    monkeypatch,
):
    monkeypatch.setenv("ARK_API_KEY", "opaque-model-value")
    monkeypatch.setenv("VOLC_SECRET_KEY", "opaque-cloud-value")
    secret = "configured-token"
    try:
        raise ValueError(
            "opaque-model-value opaque-cloud-value configured-token "
            "api_key='inline-secret' sk=inline-sk session_token=inline-sts "
            "https://user:password@provider.invalid "
            "Authorization: Bearer inline-bearer"
        )
    except ValueError as error:
        details = capture_error_details(
            error, secrets=sensitive_values({"apiKey": secret})
        )
    raw = json.dumps(details)
    for value in (
        "opaque-model-value",
        "opaque-cloud-value",
        secret,
        "inline-secret",
        "inline-sk",
        "inline-sts",
        "user:password",
        "inline-bearer",
        "raise ValueError",
    ):
        assert value not in raw
    assert "[REDACTED]" in raw


def test_utf8_and_whole_json_limits_include_escaping():
    try:
        raise ValueError("中" * 50000)
    except ValueError as error:
        result = execution_error(error)
    assert len(result["details"]["message"].encode()) <= 4096
    assert len(result["details"]["traceback"].encode()) <= 32768
    assert result["details"]["truncated"] is True
    for message in ("\x00" * 50000, "\u2028" * 50000):
        result = execution_error(ValueError(message))
        encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace(
            "\u2028", "\\u2028"
        )
        assert len(encoded.encode()) <= 65536


def test_diagnostics_failure_keeps_safe_failure_and_optional_attributes_are_guarded():
    class Unprintable(Exception):
        def __str__(self):
            raise RuntimeError("diagnostic failure")

    assert "details" not in execution_error(Unprintable())
    # A failed child collector must not be replaced by an apparently original wrapper stack.
    assert "details" not in execution_error(AdapterRunError(diagnostics_captured=True))

    class UnreadableAttribute(Exception):
        @property
        def request_id(self):
            raise RuntimeError("attribute unavailable")

        status_code = True  # bool is not an HTTP status

    details = capture_error_details(UnreadableAttribute("original"))
    assert details["message"] == "original"
    assert (
        "requestId" not in details
        and "statusCode" not in details
        and "traceId" not in details
    )


@pytest.mark.asyncio
async def test_parent_failure_reports_original_type_and_real_transport_ids(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)

    original_call = gateway.call

    async def denied(action, **kwargs):
        if action == "GetRunTaskSnapshot":
            raise GatewayError(
                "ProviderRejected", request_id="parent-request", status_code=403
            )
        return await original_call(action, **kwargs)

    gateway.call = denied
    task = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    fact = await executor.execute(task)
    assert fact["state"] == "FAILED"
    details = fact["error"]["details"]
    assert details["exceptionType"] == "veadk.evolve.errors.GatewayError"
    assert details["message"] == "ProviderRejected"
    assert details["requestId"] == "parent-request" and details["statusCode"] == 403


def test_sensitive_error_code_and_payloads_cannot_escape_diagnostics(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "opaque-secret-code")

    class UnsafeCode(Exception):
        code = "opaque-secret-code"

    result = execution_error(UnsafeCode("request body: {private request}"))
    assert result["code"] == "SDKExecutionError"
    assert "private request" not in json.dumps(result)


@pytest.mark.asyncio
async def test_legacy_string_receipt_keeps_classification_without_inventing_original_detail():
    class LegacyPipe:
        delivered = False

        def recv(self):
            if self.delivered:
                raise EOFError
            self.delivered = True
            return "request", False, "LegacyProviderError"

    host = AdapterHost(diagnostic_factory)
    host.connection = LegacyPipe()
    future = asyncio.get_running_loop().create_future()
    host._pending["request"] = future
    await host._receive()
    error = future.exception()
    assert isinstance(error, AdapterRunError)
    assert str(error) == "LegacyProviderError"
    result = execution_error(error)
    assert result["code"] == "AdapterRunError" and "details" not in result


def test_explicit_cause_and_suppressed_context_keep_the_raised_exception():
    try:
        try:
            raise ValueError("original cause")
        except ValueError as cause:
            raise RuntimeError("outer failure") from cause
    except RuntimeError as error:
        details = capture_error_details(error)
    assert details["exceptionType"] == "builtins.RuntimeError"
    assert (
        "direct cause" in details["traceback"]
        and "original cause" in details["traceback"]
    )
    try:
        try:
            raise ImportError("suppressed context")
        except ImportError:
            raise RuntimeError("outer failure") from None
    except RuntimeError as error:
        details = capture_error_details(error)
    assert "suppressed context" not in details["traceback"]
