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

"""Signed TOP transport for the single current RSI public HTTP contract."""

import asyncio
import re
from urllib.parse import urlsplit

import httpx

from ._io import json_bytes, strict_json
from .credentials import gateway_credentials
from .errors import GatewayError, GatewayErrorDetail, ProtocolError, TransportError
from .protocol import PUBLIC_FIELD_NAMES, inbound, outbound

MAX_REQUEST_BODY_BYTES = 7 * 1024**2

ACTIONS = frozenset(
    {
        "GetLocalEvalAgent",
        "GetLocalEvalAgentIntegrationGuide",
        "RegisterLocalAgentRunner",
        "HeartbeatEvalTargetAgent",
        "SyncEvalTargetAgentWorkspace",
        "CloseRunnerSession",
        "ClaimEvalTargetAgentTask",
        "ReportEvalTargetAgentTask",
        "GetEvalTargetAgentTask",
        "GetRunTaskSnapshot",
    }
)


def _error_details(error):
    values = error.get("Details", [])
    if not isinstance(values, list):
        return ()
    reasons = {
        "Required",
        "NullNotAllowed",
        "UnknownField",
        "InvalidType",
        "InvalidValue",
        "InvalidCombination",
    }
    details = []
    for item in values:
        if not isinstance(item, dict):
            continue
        field, reason = item.get("Field"), item.get("Reason")
        if (
            isinstance(field, str)
            and 0 < len(field) <= 512
            and all(part in PUBLIC_FIELD_NAMES for part in field.split("."))
            and isinstance(reason, str)
            and reason in reasons
        ):
            details.append(GatewayErrorDetail(field, reason))
    return tuple(details)


class EvolveClient:
    def __init__(self, config, *, http_client=None, credentials_provider=None):
        self.config = config
        self._client = http_client
        self._owned = http_client is None
        self._credentials = (
            gateway_credentials(config.endpoint)
            if credentials_provider is None
            else credentials_provider
        )

    def signed_request(self, action, fields):
        from volcengine.auth.SignerV4 import SignerV4
        from volcengine.base.Request import Request
        from volcengine.Credentials import Credentials

        if action not in ACTIONS:
            raise ProtocolError("UnsupportedGatewayAction")
        if (
            "WorkspaceId" in fields
            and fields["WorkspaceId"] != self.config.workspace_id
        ):
            raise ProtocolError("WorkspaceScopeMismatch")
        body = json_bytes({"WorkspaceId": self.config.workspace_id, **fields})
        if len(body) > self.config.gateway_request_limit_bytes:
            raise ProtocolError("GatewayRequestLimit")
        request = Request()
        request.schema, request.method = "https", "POST"
        request.host, request.path = urlsplit(self.config.endpoint).netloc, "/"
        request.query = {"Action": action, "Version": self.config.api_version}
        request.headers = {"Content-Type": "application/json", "Host": request.host}
        request.body = body.decode("utf-8")
        ak, sk, token = self._credentials()
        SignerV4.sign(
            request,
            Credentials(ak, sk, self.config.gateway_service, self.config.region, token),
        )
        return request.build(), request.headers, body

    async def call(self, action, *, task_type=None, **fields):
        if (
            "WorkspaceId" in fields
            and fields["WorkspaceId"] != self.config.workspace_id
        ):
            raise ProtocolError("WorkspaceScopeMismatch")
        fields = outbound(
            action,
            {"WorkspaceId": self.config.workspace_id, **fields},
            task_type=task_type,
        )
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.config.http_timeout_seconds, follow_redirects=False
            )
        for attempt in range(5):
            try:
                url, headers, body = self.signed_request(action, fields)
                async with self._client.stream(
                    "POST", url, headers=headers, content=body
                ) as response:
                    chunks, size = [], 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > 8 * 1024**2:
                            raise ProtocolError("GatewayResponseLimit")
                        chunks.append(chunk)
                    status = response.status_code
                try:
                    value = strict_json(b"".join(chunks))
                except (ValueError, RecursionError):
                    if status == 413:
                        raise GatewayError(
                            "RequestTooLarge", status_code=status
                        ) from None
                    if status >= 500 or status == 429:
                        raise TransportError(
                            "GatewayProxyFailure", status_code=status
                        ) from None
                    raise ProtocolError("InvalidGatewayJSON") from None
                if not isinstance(value, dict) or not isinstance(
                    value.get("ResponseMetadata"), dict
                ):
                    if status == 413:
                        raise GatewayError("RequestTooLarge", status_code=status)
                    if status >= 500 or status == 429:
                        raise TransportError("GatewayProxyFailure", status_code=status)
                    raise ProtocolError("InvalidGatewayEnvelope")
                metadata = value["ResponseMetadata"]
                if (
                    metadata.get("Action", action) != action
                    or metadata.get("Version", self.config.api_version)
                    != self.config.api_version
                ):
                    raise ProtocolError("GatewayResponseRouteMismatch")
                request_id = metadata.get("RequestId")
                if request_id is not None and (
                    not isinstance(request_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", request_id)
                ):
                    raise ProtocolError("InvalidGatewayRequestId")
                if metadata.get("Error"):
                    error = metadata["Error"]
                    if not isinstance(error, dict):
                        raise ProtocolError("InvalidGatewayError")
                    code = error.get("Code")
                    if not isinstance(code, str) or not re.fullmatch(
                        r"[A-Za-z0-9_.-]{1,128}", code
                    ):
                        raise ProtocolError("InvalidGatewayError")
                    transient = code in {
                        "InternalError",
                        "Throttling",
                        "TooManyRequests",
                        "ServiceUnavailable",
                        "DependencyUnavailable",
                    } or (status >= 500 and code != "IntegrationGuideUnavailable")
                    raise GatewayError(
                        code,
                        request_id=request_id,
                        status_code=status,
                        retryable=transient,
                        outcome="unknown" if transient else "rejected",
                        details=_error_details(error),
                    )
                if status == 413:
                    raise GatewayError(
                        "RequestTooLarge", request_id=request_id, status_code=status
                    )
                if status >= 500 or status == 429:
                    raise TransportError(
                        "GatewayProxyFailure", request_id=request_id, status_code=status
                    )
                if status >= 400 or not isinstance(value.get("Result"), dict):
                    raise ProtocolError("MissingGatewayResult")
                return inbound(action, value["Result"])
            except GatewayError as exc:
                exc.action = action
                if not exc.retryable or attempt == 4:
                    raise
                await asyncio.sleep(min(0.5 * 2**attempt, 4))
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                TransportError,
            ) as exc:
                if attempt == 4:
                    raise TransportError(
                        "GatewayRequestUnconfirmed",
                        action=action,
                        request_id=getattr(exc, "request_id", None),
                        status_code=getattr(exc, "status_code", None),
                    ) from None
                await asyncio.sleep(min(0.5 * 2**attempt, 4))

    async def close(self):
        if self._owned and self._client is not None:
            await self._client.aclose()
        self._client = None
