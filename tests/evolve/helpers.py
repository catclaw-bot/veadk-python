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

"""Explicit in-memory cloud fixtures. These do not verify live service compatibility."""

import asyncio
import copy
import time
from pathlib import Path

from veadk.evolve import (
    AdapterCapabilities,
    AdapterExecutionMetadata,
    AdapterResult,
    BaseAgentAdapter,
    BuildResult,
    CancelDisposition,
)
from veadk.evolve._io import digest, json_bytes
from veadk.evolve.errors import GatewayError, TransportError


class TestAdapter(BaseAgentAdapter):
    def capabilities(self):
        return AdapterCapabilities(True, True, True, True, 1)

    async def build(self, ctx):
        if ctx.adapter_config.get("buildDelay"):
            await asyncio.sleep(ctx.adapter_config["buildDelay"])
        text = (ctx.workspace / ctx.target_asset.relative_path / "SKILL.md").read_text()
        metadata_fields = {
            "adapter": {
                "name": "test-adapter",
                "version": "1",
                "codeDigest": digest(Path(__file__).read_bytes()),
            },
            "framework": {"name": "test-framework", "version": "1"},
            "agentCodeDigest": digest(Path(__file__).read_bytes()),
            "dependencies": [],
            "isolation": {
                "caseSession": "fresh",
                "mutableMemory": "case-local",
                "externalState": "none",
            },
            "limitations": [],
        }
        if ctx.adapter_config.get("missingCodeDigests"):
            metadata_fields.pop("agentCodeDigest")
            metadata_fields["adapter"].pop("codeDigest")
        metadata = AdapterExecutionMetadata.from_dict(metadata_fields)
        return BuildResult({"prefix": text, "closed": False}, metadata)

    async def run(self, agent, case, ctx):
        assert not agent["closed"]
        count = ctx.case_dir / "calls.txt"
        with count.open("a") as stream:
            stream.write("called\n")
        if case.data.get("block"):
            time.sleep(case.data["block"])
        if case.data.get("waitCancel"):
            await ctx.cancel_event.wait()
        return AdapterResult(agent["prefix"] + case.data["question"])

    async def close(self, agent):
        agent["closed"] = True

    async def cancel(self, agent, execution_id):
        return CancelDisposition.REQUESTED


def adapter_factory():
    return TestAdapter()


class MemoryObjects:
    def __init__(self, location):
        self.location, self.data = location, {}

    async def put(
        self, data, *, namespace="objects", media_type="application/octet-stream"
    ):
        sha = digest(data)
        key = self.location.key_prefix + "/" + namespace + "/" + sha
        if key in self.data:
            assert self.data[key] == data
        self.data[key] = data
        return {
            "tosAccountId": self.location.tos_account_id,
            "region": self.location.region,
            "bucket": self.location.bucket,
            "key": key,
            "sha256": sha,
        }

    async def get(self, reference, *, limit):
        data = self.data[reference["key"]]
        assert len(data) <= limit
        assert digest(data) == reference["sha256"]
        return data


class FakeGateway:
    def __init__(self, config):
        self.config = config
        self.session = "session-1"
        self.binding = {
            "agentId": config.agent_id,
            "runId": "run-1",
            "bindingId": "binding-1",
            "bindingEpoch": 1,
        }
        self.revision = 1
        self.blocked = False
        self.reconcile = False
        self.allowed_recovery = []
        self.allowed_finalize = None
        self.reports = {}
        self.tasks = {}
        self.queues = {"EXECUTION": [], "CONTROL": []}
        self.claim_replays = {}
        self.heartbeats = []
        self.workspace = None
        self.lose_terminal_ack = False
        self.closed = False
        self.registered_session = None
        self.registration_receipts = {}
        self.expired = False

    async def call(self, action, *, task_type=None, **fields):
        if action == "GetLocalEvalAgent":
            return {
                "agent": {
                    "agentId": self.config.agent_id,
                    "framework": self.config.framework,
                    "uploadLocation": self.config.upload_location.to_dict(),
                    **(
                        {"workspace": self.workspace}
                        if fields.get("includeWorkspace") and self.workspace is not None
                        else {}
                    ),
                    **(
                        {
                            "currentSession": {
                                "sessionId": self.registered_session,
                                "state": "CLOSED"
                                if self.closed
                                else "EXPIRED"
                                if self.expired
                                else "ACTIVE",
                                "expiresAt": "2099-01-01T00:00:00Z",
                            }
                        }
                        if self.registered_session
                        else {}
                    ),
                }
            }
        if action == "GetLocalEvalAgentIntegrationGuide":
            return {
                "guide": {
                    "agentId": self.config.agent_id,
                    "protocolVersion": 1,
                    "apiVersion": self.config.api_version,
                    "region": self.config.region,
                    "installCommands": "install compatible SDK",
                    "codeExamples": "complete files",
                    "environmentVariables": "configure local credentials",
                    "startCommand": "bash ./start.sh",
                }
            }
        if action == "RegisterLocalAgentRunner":
            token = fields["ClientToken"]
            if token in self.registration_receipts:
                return {"sessionId": self.registration_receipts[token]}
            if self.registered_session and not self.closed and not self.expired:
                raise GatewayError("RunnerAlreadyConnected")
            self.closed, self.expired = False, False
            self.registered_session = self.session
            self.registration_receipts[token] = self.session
            return {"sessionId": self.session}
        if action == "HeartbeatEvalTargetAgent":
            self.heartbeats.append(copy.deepcopy(fields))
            return {"sessionId": self.session}
        if action == "SyncEvalTargetAgentWorkspace":
            self.workspace = {
                "reportedSessionId": fields["sessionId"],
                "assets": fields["assets"],
                "entries": [
                    item
                    | (
                        {"artifactId": "artifact-" + str(index)}
                        if item["kind"] == "FILE"
                        else {}
                    )
                    for index, item in enumerate(fields["entries"])
                ],
            }
            return {"agentId": self.config.agent_id}
        if action == "GetRunTaskSnapshot":
            return {
                "items": list(self.tasks.values()),
                "total": len(self.tasks),
                "counts": {
                    name: sum(t["state"] == state for t in self.tasks.values())
                    for name, state in [
                        ("pending", "PENDING"),
                        ("running", "RUNNING"),
                        ("succeeded", "SUCCEEDED"),
                        ("failed", "FAILED"),
                        ("stopped", "STOPPED"),
                    ]
                },
                "runnerState": {
                    "observedAt": __import__("datetime")
                    .datetime.now(__import__("datetime").timezone.utc)
                    .isoformat(),
                    "binding": self.binding,
                    "bindingState": "BOUND",
                    "sessionId": self.session,
                    "controlRevision": self.revision,
                    "ordinaryExecutionBlocked": self.blocked,
                    "reconciliationRequired": self.reconcile,
                    "allowedRecoveryTaskIds": self.allowed_recovery,
                    **(
                        {"allowedFinalizeTaskId": self.allowed_finalize}
                        if self.allowed_finalize
                        else {}
                    ),
                },
            }
        if action == "ReportEvalTargetAgentTask":
            old = self.reports.get(fields["reportId"])
            fact = {key: value for key, value in fields.items() if key != "sessionId"}
            if old and old != fact:
                raise GatewayError("ReportConflict")
            self.reports[fields["reportId"]] = fact
            if fields["agentTaskId"] in self.tasks:
                task = self.tasks[fields["agentTaskId"]]
                task.update(state=fields["state"])
                if fields["state"] in {"SUCCEEDED", "FAILED", "STOPPED"}:
                    task.update(
                        confirmedReportId=fields["reportId"],
                        result=fields.get("result"),
                        error=fields.get("error"),
                    )
            if self.lose_terminal_ack and fields["state"] in {
                "SUCCEEDED",
                "FAILED",
                "STOPPED",
            }:
                self.lose_terminal_ack = False
                raise TransportError("SimulatedLostACK")
            return {"reportId": fields["reportId"]}
        if action == "GetEvalTargetAgentTask":
            return {"task": copy.deepcopy(self.tasks[fields["agentTaskId"]])}
        if action == "ClaimEvalTargetAgentTask":
            token = fields["ClientToken"]
            if token not in self.claim_replays:
                queue = self.queues[fields["queueMode"]]
                self.claim_replays[token] = [queue.pop(0)] if queue else []
            return {"tasks": copy.deepcopy(self.claim_replays[token])}
        if action == "CloseRunnerSession":
            self.closed = True
            return {"sessionId": fields["sessionId"]}
        raise AssertionError(action)

    async def close(self):
        self.closed = True

    def task(self, kind, payload, *, identifier=None, timeout=5):
        identifier = identifier or kind.lower() + "-" + str(len(self.tasks))
        task = {
            "agentTaskId": identifier,
            "agentId": self.config.agent_id,
            "runId": "run-1",
            "binding": copy.deepcopy(self.binding),
            "taskType": kind,
            "purpose": "INITIALIZE" if kind == "PrepareRun" else "TRAIN",
            "controlRevision": self.revision,
            "executionTimeoutSeconds": timeout,
            "state": "RUNNING",
            "payload": payload,
            "attempt": {
                "attemptId": "attempt-" + identifier,
                "sessionId": self.session,
                "state": "PENDING",
            },
        }
        self.tasks[identifier] = copy.deepcopy(task)
        return task


async def snapshot(objects, root, assets, revision):
    entries = []
    for path in sorted(root.rglob("*")):
        if ".rsi" in path.relative_to(root).parts:
            continue
        relative = path.relative_to(root).as_posix()
        item = {"path": relative, "kind": "DIRECTORY" if path.is_dir() else "FILE"}
        if path.is_file():
            item["content"] = await objects.put(path.read_bytes())
        entries.append(item)
    body = {
        "schemaVersion": 1,
        "revisionId": revision,
        "assets": assets,
        "entries": entries,
    }
    return {"revisionId": revision, "manifest": await objects.put(json_bytes(body))}


async def eventually(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.03)
    raise AssertionError("Condition did not become true")
