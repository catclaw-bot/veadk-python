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

"""OS observations distinguish actual old-process exit from an unrelated host/PID."""

import pytest

from veadk.evolve import host_identity as identity


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("alive", "UNVERIFIED"),
        ("gone", "ABSENT"),
        ("reused", "ABSENT"),
        ("other-machine", "UNVERIFIED"),
        ("other-boot", "ABSENT"),
        ("permission", "UNVERIFIED"),
        ("legacy", "UNVERIFIED"),
        ("missing-start", "UNVERIFIED"),
        ("closed", "ABSENT"),
    ],
)
def test_original_host_identity(scenario, expected, monkeypatch):
    record = {
        "pid": 1234,
        "hostId": "original",
        "scope": {"machine": "same", "boot": "boot"},
        "startedAt": "start",
    }
    monkeypatch.setattr(identity, "_scope", lambda: {"machine": "same", "boot": "boot"})
    monkeypatch.setattr(
        identity, "_started", lambda pid: "later" if scenario == "reused" else "start"
    )
    calls = []

    def probe(pid, signal):
        calls.append((pid, signal))
        if scenario == "gone":
            raise ProcessLookupError
        if scenario == "permission":
            raise PermissionError

    monkeypatch.setattr(identity.os, "kill", probe)
    if scenario == "other-machine":
        record["scope"]["machine"] = "different"
    if scenario == "other-boot":
        record["scope"]["boot"] = "earlier"
    if scenario == "legacy":
        record = {"pid": 1234}
    if scenario == "missing-start":
        record["startedAt"] = None
    if scenario == "closed":
        record["closed"] = True
    assert identity.host_presence(record) == expected
    assert all(signal == 0 for _, signal in calls), (
        "identity probing must never terminate a PID"
    )
    if scenario in {"other-machine", "other-boot", "legacy", "missing-start", "closed"}:
        assert calls == []


def test_linux_process_start_uses_kernel_ticks_without_ps(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(identity.platform, "system", lambda: "Linux")
    # Field 3 begins after comm; field 22 is index 19 in the remainder.
    raw = "42 (name with ) parentheses) " + " ".join(
        ["S"] + ["0"] * 18 + ["87654321"] + ["0"] * 5
    )
    monkeypatch.setattr(Path, "read_text", lambda path: raw)
    monkeypatch.setattr(
        identity,
        "_command",
        lambda args: pytest.fail("Linux start identity must not require ps"),
    )
    assert identity._started(42) == "87654321"
