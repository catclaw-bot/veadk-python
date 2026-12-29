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

"""Cross-repository probe, invoked by RSI's isolated HTTP/Kitex/Postgres test.

Only the in-process test server is contacted. No IAM, TOS, model or cloud credentials
are used. Input on stdin supplies identities for an already-created local Attempt.
"""

import asyncio
import copy
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from veadk.evolve import AdapterCapabilities, BaseAgentAdapter
from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.config import GatewayConfig
from veadk.evolve.diagnostics import execution_error
from veadk.evolve.errors import AdapterRunError, GatewayError
from veadk.evolve.gateway import EvolveClient
from veadk.evolve.persistence import LocalStateStore


class AuthenticationError(Exception):
    request_id = "real-probe-provider-request"
    trace_id = "real-probe-trace"
    status_code = 401


class ProbeAdapter(BaseAgentAdapter):
    def capabilities(self):
        return AdapterCapabilities(True, True, True, True, 1)

    async def build(self, ctx):
        raise AuthenticationError("Model rejected credential; api_key=probe-credential")

    async def run(self, agent, case, ctx):
        raise AssertionError("probe must not run inference")

    async def close(self, agent):
        pass


@dataclass
class ProbeContext:
    run_id: str = "probe-run"
    binding_id: str = "probe-binding"
    binding_epoch: int = 1
    activation_id: str = "probe-activation"
    cancel_event: object = None
    adapter_config: dict = field(default_factory=dict)


def probe_factory():
    return ProbeAdapter()


class LocalServerTransport(httpx.AsyncBaseTransport):
    def __init__(self, address):
        self.address = httpx.URL("http://" + address)
        self.transport = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        request.url = request.url.copy_with(
            scheme="http", host=self.address.host, port=self.address.port
        )
        request.headers["X-Account-Id"] = "test-account"
        request.headers["X-Top-User-Id"] = "cross-repository-probe"
        return await self.transport.handle_async_request(request)

    async def aclose(self):
        await self.transport.aclose()


async def main(inputs):
    host = AdapterHost(probe_factory)
    await host.open()
    try:
        try:
            await host.call("build", ProbeContext())
        except AdapterRunError as error:
            diagnostic = execution_error(error)
        else:
            raise AssertionError("controlled build must fail")
    finally:
        await host.close()
    assert diagnostic["details"]["exceptionType"].endswith(".AuthenticationError")
    assert "probe-credential" not in json.dumps(diagnostic)
    fact = inputs["fact"] | {"error": diagnostic}
    http = httpx.AsyncClient(transport=LocalServerTransport(inputs["address"]))
    client = EvolveClient(
        GatewayConfig(workspace_id=fact["WorkspaceId"]),
        http_client=http,
        credentials_provider=lambda: ("probe-ak", "probe-sk", ""),
    )
    try:
        with tempfile.TemporaryDirectory(prefix="rsi-diagnostic-outbox-") as directory:
            store = LocalStateStore(Path(directory))
            store.save_report(fact)
            response = await client.call(
                "ReportEvalTargetAgentTask",
                task_type="StopRun",
                **fact,
                sessionId=inputs["sessionId"],
            )
            assert response["reportId"] == fact["reportId"]
            # Intentionally lose the acknowledgement and reopen the original durable fact.
            reopened = LocalStateStore(Path(directory))
            original = reopened.pending_reports()[0]["fact"]
            assert original == fact
            response = await client.call(
                "ReportEvalTargetAgentTask",
                task_type="StopRun",
                **original,
                sessionId=inputs["sessionId"],
            )
            reopened.acknowledge(response["reportId"])
            assert not reopened.pending_reports()
            for action in ("GetEvalTargetAgentTask", "GetRunTaskSnapshot"):
                fields = (
                    {"agentTaskId": fact["agentTaskId"]}
                    if action == "GetEvalTargetAgentTask"
                    else {"runId": fact["runId"]}
                )
                for include in (False, True):
                    response = await client.call(
                        action, **fields, includeErrorDetails=include
                    )
                    view = (
                        response["task"]
                        if action == "GetEvalTargetAgentTask"
                        else next(
                            item
                            for item in response["items"]
                            if item["agentTaskId"] == fact["agentTaskId"]
                        )
                    )
                    assert view["attempt"]["attemptId"] == fact["attemptId"]
                    assert view["confirmedReportId"] == fact["reportId"]
                    if include:
                        assert view["error"] == diagnostic
                    else:
                        assert "details" not in view["error"]
            modified = copy.deepcopy(original)
            modified["error"]["details"]["traceback"] += "changed"
            try:
                await client.call(
                    "ReportEvalTargetAgentTask",
                    task_type="StopRun",
                    **modified,
                    sessionId=inputs["sessionId"],
                )
            except GatewayError as error:
                assert error.code == "ReportConflict", error.code
            else:
                raise AssertionError("changed immutable fact accepted")
    finally:
        await http.aclose()
    print(
        "Child capture -> SDK outbox/reopen -> HTTP/Kitex/Postgres -> detailed queries: passed"
    )


if __name__ == "__main__":
    asyncio.run(main(json.load(sys.stdin)))
