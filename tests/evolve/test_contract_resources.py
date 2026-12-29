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

import hashlib
import json
from importlib.resources import files
from pathlib import Path

from veadk.evolve._version import API_VERSION, SDK_VERSION
from veadk.evolve.gateway import ACTIONS


def test_bundled_contracts_match_the_pinned_upstream_projection():
    resources = files("veadk.evolve").joinpath("contracts")
    lock = json.loads(resources.joinpath("source-lock.json").read_bytes())
    assert lock["sdkVersion"] == SDK_VERSION
    assert lock["veadkImport"]["sourceCommit"] == (
        "a56d9698f1446b8abbb29a640c4ca9b97134d8e6"
    )
    digests = {item["path"]: item["sha256"] for item in lock["gateway"]["sdkArtifacts"]}
    fixtures = Path(__file__).with_name("fixtures")
    for name in ("rsi-wire-schema.json", "openapi-field-mapping.json"):
        assert (
            hashlib.sha256(resources.joinpath(name).read_bytes()).hexdigest()
            == digests[f"contracts/{name}"]
        )
    for name in ("openapi-actions.json", "openapi.schema.json"):
        assert (
            hashlib.sha256((fixtures / name).read_bytes()).hexdigest()
            == digests[f"contracts/{name}"]
        )
    assert (
        hashlib.sha256(resources.joinpath("atif.schema.json").read_bytes()).hexdigest()
        == lock["atif"]["sha256"]
    )
    wire = json.loads(resources.joinpath("rsi-wire-schema.json").read_bytes())
    public = json.loads((fixtures / "openapi.schema.json").read_bytes())
    assert wire["apiVersion"] == public["apiVersion"] == API_VERSION
    assert set(wire["actions"]) == ACTIONS == set(lock["gateway"]["actions"])
    assert len(ACTIONS) == 10
    assert wire["$defs"] == public["$defs"]
    for name, action in wire["actions"].items():
        assert action["request"] == public["actions"][name]["request"]
        assert action["response"] == public["actions"][name]["response"]
