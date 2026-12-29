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

"""Optional veADK adapter. Framework imports are lazy and never required for offline conversion."""

import hashlib
import inspect
import os
from dataclasses import dataclass
from pathlib import Path

from .._io import atomic_write, checked_file, json_bytes
from ..errors import ConfigurationError, EvidenceMissingError
from ..models import AdapterCapabilities, AdapterResult, BuildResult
from ..trajectory import (
    AtifAgent,
    TrajectoryBinding,
    TrajectoryQuality,
    convert_otel_file,
)
from .base import BaseAgentAdapter


@dataclass
class _Handle:
    agent: object
    runner: object
    tracer: object


class VeadkAdapter(BaseAgentAdapter):
    def __init__(
        self, *, agent_factory, input_mapper, metadata_factory, capture_trajectory=True
    ):
        self.agent_factory = agent_factory
        self.input_mapper = input_mapper
        self.metadata_factory = metadata_factory
        self.capture_trajectory = capture_trajectory
        self._agent_name = None
        self._agent_version = None

    def capabilities(self):
        return AdapterCapabilities(True, True, True, False, 1, True)

    def rollout_replay_safety(self, ctx):
        # Explicit integration contract: no inference/tool state can be inferred from exception text.
        from ..retry import replay_contract_valid

        value = ctx.adapter_config.get("rolloutReplaySafety")
        return dict(value) if replay_contract_valid(value) else None

    def classify_rollout_failure(self, error, ctx):
        if self.rollout_replay_safety(ctx) is None or not getattr(
            error, "veadk_inference_failure", False
        ):
            return None
        # Only typed provider errors with reliable status are classified, never string matching.
        module = type(error).__module__
        if not module.startswith(("openai", "httpx", "google.genai", "volcengine")):
            return None
        status = getattr(error, "status_code", None)
        category = (
            "RATE_LIMITED"
            if status == 429
            else "TRANSIENT_DEPENDENCY"
            if status in {502, 503, 504}
            else None
        )
        if category is None:
            return None
        return dict(
            stage="INFERENCE",
            category=category,
            executionSettled=True,
            safeToReplay=True,
            instanceReusable=True,
        )

    async def build(self, ctx):
        self.capabilities()
        from veadk import Runner
        from veadk.memory.short_term_memory import ShortTermMemory
        from veadk.tracing.telemetry.opentelemetry_tracer import OpentelemetryTracer

        agent = self.agent_factory(ctx)
        if inspect.isawaitable(agent):
            agent = await agent
        tracer = None
        # Don't collect Evolve trace evidence merely because a task requests it.
        if self.capture_trajectory and (
            os.environ.get("OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT", "").lower()
            == "true"
        ):
            tracers = list(agent.tracers or [])
            tracer = next(
                (item for item in tracers if isinstance(item, OpentelemetryTracer)),
                None,
            )
            if tracer is None:
                tracer = OpentelemetryTracer()
                tracers.append(tracer)
                agent.tracers = tracers
        runner = Runner(
            agent=agent,
            short_term_memory=ShortTermMemory(backend="local"),
            app_name="evolve_agent",
            user_id="evolve_user",
        )
        try:
            metadata = self.metadata_factory(ctx, agent)
            if inspect.isawaitable(metadata):
                metadata = await metadata
            self._agent_name = agent.name
            self._agent_version = metadata.values["adapter"]["version"]
            return BuildResult(_Handle(agent, runner, tracer), metadata)
        except BaseException:
            await runner.close()
            raise

    async def run(self, agent, case, ctx):
        message = (
            case.input
            if case.target_input_field is not None
            else self.input_mapper(case)
        )
        if not isinstance(message, str):
            raise ConfigurationError("input_mapper must return a string")
        session = "evolve_" + hashlib.sha256(ctx.execution_id.encode()).hexdigest()
        user = agent.runner.user_id
        try:
            try:
                output = await agent.runner.run(
                    messages=message, user_id=user, session_id=session
                )
            except Exception as error:
                try:
                    error.veadk_inference_failure = True
                except (AttributeError, TypeError):
                    pass  # Preserve exceptions that do not allow diagnostic attributes.
                raise
            # Retain the real output even if framework trace export fails next.
            atomic_write(
                ctx.case_dir / "veadk-output.json",
                json_bytes({"output": output}),
                overwrite=False,
            )
            if agent.tracer is not None:
                dumped = agent.tracer.dump(
                    user_id=user, session_id=session, path=str(ctx.case_dir)
                )
                if dumped:
                    data = checked_file(
                        Path(dumped).absolute(), limit=32 * 1024**2, root=ctx.case_dir
                    )
                    path = ctx.case_dir / "trace.json"
                    if Path(dumped).absolute() != path:
                        atomic_write(path, data, overwrite=False)
                elif ctx.require_trajectory:
                    raise EvidenceMissingError("VeadkTraceExportMissing")
            return AdapterResult(output)
        finally:
            active = await agent.runner.session_service.get_session(
                app_name=agent.runner.app_name, user_id=user, session_id=session
            )
            if active is not None:
                await agent.runner.session_service.delete_session(
                    app_name=agent.runner.app_name, user_id=user, session_id=session
                )

    async def collect_trajectory(self, ctx, result):
        source = ctx.case_dir / "trace.json"
        if not source.exists():
            return None
        converted = convert_otel_file(
            source,
            output_path=ctx.case_dir / "trajectory.atif.json",
            agent=AtifAgent(self._agent_name, self._agent_version),
            input_format="veadk-dump",
            profile="veadk-v1",
            binding=TrajectoryBinding.from_context(ctx),
        )
        if (
            not ctx.require_trajectory
            and converted.quality != TrajectoryQuality.COMPLETE
        ):
            return None
        return converted.as_evidence()

    async def close(self, agent):
        await agent.runner.close()
