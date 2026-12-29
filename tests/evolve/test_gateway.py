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

import httpx
import pytest

from veadk.evolve import AdapterCapabilities, RunnerConfig, UploadLocation
from veadk.evolve.errors import GatewayError, ProtocolError
from veadk.evolve.gateway import EvolveClient


@pytest.mark.asyncio
async def test_signed_top_request_preserves_wire_names_body_and_scope():
    config = RunnerConfig(
        workspace_id="w",
        agent_id="a",
        upload_location=UploadLocation(
            "account", "cn-beijing", "agentkit-platform-test", "w/a"
        ),
    )
    captured = []
    registration = {
        "agentId": "a",
        "runnerName": "test-runner",
        "sdkVersion": "0.1.0",
        "framework": "CUSTOM",
        "capabilities": AdapterCapabilities().to_dict(),
        "ClientToken": "stable-token",
    }

    def respond(request):
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "ResponseMetadata": {"RequestId": "request-1"},
                "Result": {"SessionId": "session-1"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        gateway = EvolveClient(
            config,
            http_client=http,
            credentials_provider=lambda: ("test-ak", "test-sk", "test-sts"),
        )
        assert await gateway.call("RegisterLocalAgentRunner", **registration) == {
            "sessionId": "session-1"
        }
    request = captured[0]
    assert request.url.params["Action"] == "RegisterLocalAgentRunner"
    assert request.url.params["Version"] == "2026-10-30"
    assert json.loads(request.content) == {
        "WorkspaceId": "w",
        "AgentId": "a",
        "RunnerName": "test-runner",
        "SdkVersion": "0.1.0",
        "Framework": "Custom",
        "ClientToken": "stable-token",
        "Capabilities": {
            key[0].upper() + key[1:]: value
            for key, value in registration["capabilities"].items()
        },
    }
    assert "/cn-beijing/agentkit/request" in request.headers["Authorization"]
    assert request.headers["X-Security-Token"] == "test-sts"
    assert b"test-sk" not in request.content


@pytest.mark.asyncio
async def test_gateway_error_never_echoes_response_body_or_credentials():
    config = RunnerConfig(
        workspace_id="w",
        agent_id="a",
        upload_location=UploadLocation(
            "account", "cn-beijing", "agentkit-platform-test", "w/a"
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                400,
                json={
                    "ResponseMetadata": {
                        "Error": {
                            "Code": "AccessDenied",
                            "Message": "sensitive-response-body",
                        }
                    }
                },
            )
        )
    ) as http:
        gateway = EvolveClient(
            config, http_client=http, credentials_provider=lambda: ("ak", "sk", "")
        )
        with pytest.raises(GatewayError) as caught:
            await gateway.call("GetLocalEvalAgent", agentId="a")
    assert str(caught.value) == "AccessDenied"


@pytest.mark.parametrize("piece", ["x", "汉", '\n"'])
def test_request_limit_counts_complete_serialized_utf8_body(piece):
    config = RunnerConfig(
        workspace_id="w",
        agent_id="a",
        upload_location=UploadLocation(
            "account", "cn-beijing", "agentkit-platform-test", "w/a"
        ),
    )
    credential_reads = []

    def credentials():
        credential_reads.append(True)
        return "test-ak", "test-sk", ""

    client = EvolveClient(config, credentials_provider=credentials)
    limit = 7 * 1024**2
    overhead = len(b'{"WorkspaceId":"w","padding":""}')
    piece_size = len(json.dumps(piece, ensure_ascii=False)[1:-1].encode("utf-8"))
    for size in (limit - 1, limit, limit + 1):
        count, remainder = divmod(size - overhead, piece_size)
        fields = {"padding": piece * count + "x" * remainder}
        expected = json.dumps(
            {"WorkspaceId": "w", **fields}, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        assert len(expected) == size
        before = len(credential_reads)
        if size > limit:
            with pytest.raises(ProtocolError, match="GatewayRequestLimit"):
                client.signed_request("SyncEvalTargetAgentWorkspace", fields)
            assert len(credential_reads) == before
        else:
            _, _, body = client.signed_request("SyncEvalTargetAgentWorkspace", fields)
            assert body == expected
            assert len(credential_reads) == before + 1
