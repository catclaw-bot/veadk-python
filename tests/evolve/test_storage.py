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

"""Official TOS client adapter contract; explicit byte-store fixture, no cloud IO."""

import io

import pytest

from veadk.evolve import UploadLocation
from veadk.evolve.errors import WorkspaceError
from veadk.evolve.storage import TosObjectStore


REGIONAL_ENDPOINTS = [
    ("cn-beijing", "https://tos-cn-beijing.volces.com"),
    ("cn-shanghai", "https://tos-cn-shanghai.volces.com"),
    ("ap-southeast-1", "https://tos-ap-southeast-1.bytepluses.com"),
]


@pytest.mark.parametrize(("region", "endpoint"), REGIONAL_ENDPOINTS)
@pytest.mark.asyncio
async def test_scoped_immutable_upload_download_digest_and_fresh_credentials(
    region, endpoint
):
    location = UploadLocation("account", region, "agentkit-platform-test", "w/a")
    values, options, writes = {}, [], []
    tokens = iter(["token-1", "token-2", "token-3", "token-4"])

    class Client:
        def __init__(self, *args, **kwargs):
            options.append(kwargs)
            self.closed = False

        def put_object(self, bucket, key, **kwargs):
            writes.append(kwargs)
            assert not self.closed
            values[key] = kwargs["content"]

        def get_object(self, bucket, key):
            result = io.BytesIO(values[key])
            result.content_length = len(values[key])
            return result

        def close(self):
            self.closed = True

    store = TosObjectStore(
        location,
        credentials_provider=lambda: ("fixture-ak", "fixture-sk", next(tokens)),
        client_factory=Client,
    )
    ref = await store.put(b"original")
    assert writes[0]["forbid_overwrite"] is True
    assert writes[0]["content_length"] == 8
    assert await store.get(ref, limit=8) == b"original"
    assert [item["security_token"] for item in options] == ["token-1", "token-2"]
    assert all(
        item["endpoint"] == endpoint and item["region"] == region for item in options
    )
    with pytest.raises(WorkspaceError, match="ObjectScopeMismatch"):
        await store.get(ref | {"bucket": "agentkit-platform-other"}, limit=8)
    assert len(options) == 2
    with pytest.raises(WorkspaceError, match="ObjectSizeLimit"):
        await store.get(ref, limit=7)
    values[ref["key"]] = b"changed!"
    with pytest.raises(WorkspaceError, match="ObjectDigestMismatch"):
        await store.get(ref, limit=8)


@pytest.mark.parametrize(("region", "endpoint"), REGIONAL_ENDPOINTS)
def test_worker_uses_the_registered_tos_region(monkeypatch, region, endpoint):
    import tos

    from veadk.evolve._io import digest
    from veadk.evolve.storage_worker import serve

    location = UploadLocation("account", region, "agentkit-platform-test", "w/a")
    raw = b"fixture body"
    reference = {"bucket": location.bucket, "key": "w/a/object", "sha256": digest(raw)}
    values, options, replies, closed = {}, [], [], []

    class Client:
        def __init__(self, *args, **kwargs):
            options.append(kwargs)

        def put_object(self, bucket, key, **kwargs):
            values[bucket, key] = kwargs["content"]

        def get_object(self, bucket, key):
            body = io.BytesIO(values[bucket, key])
            body.content_length = len(raw)
            return body

        def close(self):
            closed.append("client")

    requests = iter(
        [
            (
                "put",
                location,
                ("fixture-ak", "fixture-sk", "first"),
                (reference, raw, "text/plain"),
            ),
            (
                "get",
                location,
                ("fixture-ak", "fixture-sk", "next"),
                (reference, len(raw)),
            ),
            None,
        ]
    )

    class Connection:
        def recv(self):
            return next(requests)

        def send(self, response):
            replies.append(response)

        def close(self):
            closed.append("worker")

    monkeypatch.setattr(tos, "TosClientV2", Client)
    serve(Connection())
    assert replies == [(True, True), (True, raw)]
    assert closed == ["client", "client", "worker"]
    assert [item["security_token"] for item in options] == ["first", "next"]
    assert all(
        item["endpoint"] == endpoint and item["region"] == region for item in options
    )
