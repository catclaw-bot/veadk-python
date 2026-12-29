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

from typing import Generic, Protocol, TypeVar

from ..models import (
    AdapterCapabilities,
    AdapterResult,
    BuildContext,
    BuildResult,
    CancelDisposition,
    CaseContext,
    CaseInput,
)

AgentT = TypeVar("AgentT")


class AgentAdapter(Protocol[AgentT]):
    def capabilities(self) -> AdapterCapabilities: ...
    async def build(self, ctx: BuildContext) -> BuildResult[AgentT]: ...
    async def run(
        self, agent: AgentT, case: CaseInput, ctx: CaseContext
    ) -> AdapterResult: ...
    async def close(self, agent: AgentT) -> None: ...
    async def cancel(self, agent: AgentT, execution_id: str) -> CancelDisposition: ...
    async def collect_artifacts(self, ctx: CaseContext, result: AdapterResult): ...
    async def collect_trajectory(self, ctx: CaseContext, result: AdapterResult): ...


class BaseAgentAdapter(Generic[AgentT]):
    def capabilities(self):
        return AdapterCapabilities()

    async def build(self, ctx):
        """Return the owned instance; release partial resources before raising an error."""
        raise NotImplementedError

    def rollout_replay_safety(self, ctx):
        """Return a frozen read-only/idempotency contract, or None (default deny)."""
        return None

    def classify_rollout_failure(self, error, ctx):
        """Return bounded semantic FailureInfo after a settled invocation, or None."""
        return None

    async def run(self, agent, case, ctx):
        raise NotImplementedError

    async def close(self, agent):
        """Return only after local instance cleanup completes; raise if its result is unknown."""
        raise NotImplementedError

    async def cancel(self, agent, execution_id):
        return CancelDisposition.UNSUPPORTED

    async def collect_artifacts(self, ctx, result):
        return list(result.artifacts)

    async def collect_trajectory(self, ctx, result):
        return result.trajectory
