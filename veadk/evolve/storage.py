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

"""Scoped immutable TOS storage; no credentials appear in ObjectRef."""

import asyncio
from typing import Protocol

from ._io import digest, safe_path, sha256_string
from .credentials import environment_credentials
from .errors import WorkspaceError


class ObjectStore(Protocol):
    async def put(
        self, data: bytes, *, namespace="objects", media_type="application/octet-stream"
    ) -> dict: ...
    async def get(self, reference: dict, *, limit: int) -> bytes: ...


def resolve_tos_endpoint(region: str) -> str:
    """Route the registered TOS region independently of the Gateway provider."""
    suffix = "bytepluses.com" if region == "ap-southeast-1" else "volces.com"
    return f"https://tos-{region}.{suffix}"


def validate_reference(reference, location):
    if not isinstance(reference, dict) or set(reference) != {
        "tosAccountId",
        "region",
        "bucket",
        "key",
        "sha256",
    }:
        raise WorkspaceError("InvalidObjectReference")
    for name, expected in (
        ("tosAccountId", location.tos_account_id),
        ("region", location.region),
        ("bucket", location.bucket),
    ):
        if reference[name] != expected:
            raise WorkspaceError("ObjectScopeMismatch")
    key = safe_path(reference["key"])
    if not key.startswith(location.key_prefix.rstrip("/") + "/"):
        raise WorkspaceError("ObjectPrefixMismatch")
    sha256_string(reference["sha256"])
    return reference


class TosObjectStore:
    def __init__(
        self,
        location,
        *,
        credentials_provider=environment_credentials,
        client_factory=None,
    ):
        self.location = location
        self._credentials = credentials_provider
        self._factory = client_factory
        from .storage_worker import ObjectWorker

        self._worker = ObjectWorker()

    def _client(self):
        import tos

        ak, sk, token = self._credentials()
        factory = self._factory or tos.TosClientV2
        return factory(
            ak,
            sk,
            endpoint=resolve_tos_endpoint(self.location.region),
            region=self.location.region,
            security_token=token or None,
            connection_time=10,
            socket_timeout=10,
            max_retry_count=2,
        )

    async def put(
        self, data, *, namespace="objects", media_type="application/octet-stream"
    ):
        if not isinstance(data, bytes) or len(data) > 64 * 1024**2:
            raise WorkspaceError("ObjectSizeOrTypeLimit")
        safe_path(namespace)
        sha = digest(data)
        reference = {
            "tosAccountId": self.location.tos_account_id,
            "region": self.location.region,
            "bucket": self.location.bucket,
            "key": f"{self.location.key_prefix}/{namespace}/{sha}",
            "sha256": sha,
        }

        if self._factory is not None:
            # Explicit client fixture injection; production Runner uses ObjectWorker.
            await asyncio.to_thread(self._put_sync, reference, data, media_type)
        else:
            await self._worker.call(
                "put", self.location, self._credentials(), (reference, data, media_type)
            )
        return reference

    def _put_sync(self, reference, data, media_type):
        import tos

        client = self._client()
        try:
            try:
                client.put_object(
                    self.location.bucket,
                    reference["key"],
                    content=data,
                    content_length=len(data),
                    content_sha256=reference["sha256"],
                    content_type=media_type,
                    forbid_overwrite=True,
                )
            except tos.exceptions.TosServerError as exc:
                if exc.status_code != 409:
                    raise WorkspaceError("ObjectUploadFailed") from None
                if self._download(client, reference, len(data)) != data:
                    raise WorkspaceError("ImmutableObjectConflict")
        finally:
            client.close()
        return True

    def _download(self, client, reference, limit):
        result = client.get_object(reference["bucket"], reference["key"])
        data, size = [], 0
        try:
            if result.content_length is not None and result.content_length > limit:
                raise WorkspaceError("ObjectSizeLimit")
            while chunk := result.read(64 * 1024):
                size += len(chunk)
                if size > limit:
                    raise WorkspaceError("ObjectSizeLimit")
                data.append(chunk)
        finally:
            if hasattr(result, "close"):
                result.close()
        raw = b"".join(data)
        if digest(raw) != reference["sha256"]:
            raise WorkspaceError("ObjectDigestMismatch")
        return raw

    async def get(self, reference, *, limit):
        validate_reference(reference, self.location)

        if self._factory is not None:
            return await asyncio.to_thread(self._get_sync, reference, limit)
        return await self._worker.call(
            "get", self.location, self._credentials(), (reference, limit)
        )

    def _get_sync(self, reference, limit):
        client = self._client()
        try:
            return self._download(client, reference, limit)
        finally:
            client.close()

    async def aclose(self, *, deadline=None):
        await self._worker.close(deadline=deadline)

    def abort(self):
        self._worker.closed = True
        return self._worker.abort()
