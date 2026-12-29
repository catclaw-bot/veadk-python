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

import json
from dataclasses import replace

import httpx
import pytest

from veadk.evolve.errors import GatewayError, ProtocolError

from .test_protocol_alignment import client_for, envelope
from .test_runtime import config


@pytest.mark.asyncio
async def test_complete_request_budget_includes_workspace_unicode_and_escaping(
    tmp_path,
):
    cfg = replace(config(tmp_path), gateway_request_limit_bytes=500)
    gateway = client_for(
        cfg, lambda _: httpx.Response(200, json=envelope({"agentId": "a"}))
    )
    fields = {
        "agentId": "a",
        "sessionId": "s",
        "ClientToken": "fixed",
        "assets": [],
        "entries": [],
    }
    # Exercise final serialization independently of source scanning or semantic validation.
    prefix = json.dumps(
        {"WorkspaceId": "w", **fields},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    fields["agentId"] = "a" + "x" * (500 - len(prefix))
    assert len(gateway.signed_request("SyncEvalTargetAgentWorkspace", fields)[2]) == 500
    fields["agentId"] += "x"
    with pytest.raises(ProtocolError, match="GatewayRequestLimit"):
        gateway.signed_request("SyncEvalTargetAgentWorkspace", fields)
    fields["agentId"] = '"\n中' * 200
    with pytest.raises(ProtocolError, match="GatewayRequestLimit"):
        gateway.signed_request("SyncEvalTargetAgentWorkspace", fields)
    await gateway._client.aclose()


@pytest.mark.parametrize(
    "status,code,retries,outcome",
    [
        (503, "IntegrationGuideUnavailable", 1, "rejected"),
        (503, "DependencyUnavailable", 5, "unknown"),
        (429, "Throttling", 5, "unknown"),
        (403, "AccessDenied", 1, "rejected"),
    ],
)
@pytest.mark.asyncio
async def test_structured_errors_keep_safe_classification_and_request_id(
    tmp_path, monkeypatch, status, code, retries, outcome
):
    captured = []

    def respond(request):
        captured.append(request.content)
        return httpx.Response(
            status,
            json={
                "ResponseMetadata": {
                    "RequestId": "safe-request",
                    "Error": {"Code": code, "Message": "must-not-be-logged"},
                }
            },
        )

    gateway = client_for(config(tmp_path), respond)

    async def instant(_):
        pass

    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", instant)
    try:
        with pytest.raises(GatewayError) as caught:
            await gateway.call("GetLocalEvalAgentIntegrationGuide", agentId="a")
        assert caught.value.code == code and caught.value.request_id == "safe-request"
        assert caught.value.outcome == outcome
        assert len(captured) == retries and len(set(captured)) == 1
        assert "must-not-be-logged" not in str(caught.value)
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_plain_http_413_is_a_definite_rejection(tmp_path):
    gateway = client_for(
        config(tmp_path), lambda _: httpx.Response(413, text="proxy content too large")
    )
    try:
        with pytest.raises(GatewayError) as caught:
            await gateway.call("GetLocalEvalAgent", agentId="a")
        assert (
            caught.value.code == "RequestTooLarge"
            and caught.value.outcome == "rejected"
            and not caught.value.retryable
        )
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize("failure", ["proxy-502", "proxy-429", "interrupted-body"])
@pytest.mark.asyncio
async def test_proxy_and_interrupted_body_keep_identical_retry_body(
    tmp_path, monkeypatch, failure
):
    from veadk.evolve.errors import TransportError

    requests = []

    class Interrupted(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"ResponseMetadata":'
            raise httpx.RemoteProtocolError("private details")

    def respond(request):
        requests.append(request.content)
        return (
            httpx.Response(200, stream=Interrupted())
            if failure == "interrupted-body"
            else httpx.Response(
                502 if failure == "proxy-502" else 429, text="private proxy page"
            )
        )

    async def instant(_):
        pass

    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", instant)
    gateway = client_for(config(tmp_path), respond)
    try:
        with pytest.raises(TransportError) as caught:
            await gateway.call("GetLocalEvalAgent", agentId="a")
        assert (
            caught.value.outcome == "unknown"
            and len(requests) == 5
            and len(set(requests)) == 1
        )
        assert "private" not in str(caught.value)
    finally:
        await gateway._client.aclose()
