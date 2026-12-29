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

"""Public Evolve SDK API."""

from typing import TYPE_CHECKING

from ._version import SDK_VERSION
from .adapters import AgentAdapter, BaseAgentAdapter
from .config import GatewayConfig, RunnerConfig, UploadLocation
from .integration import (
    fetch_runner_config,
    initialize,
    load_integration,
    run_integration,
)
from .models import (
    AdapterCapabilities,
    AdapterExecutionMetadata,
    AdapterFactory,
    AdapterResult,
    AssetDescriptor,
    BuildContext,
    BuildResult,
    CancelDisposition,
    CaseContext,
    CaseInput,
    CaseRef,
    EvidenceSource,
    EvolveTargetRef,
)

if TYPE_CHECKING:
    from .runtime import EvolveRunner


def __getattr__(name):
    if name == "EvolveRunner":
        from .runtime import EvolveRunner

        return EvolveRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = SDK_VERSION
__all__ = [
    "EvolveRunner",
    "GatewayConfig",
    "AgentAdapter",
    "BaseAgentAdapter",
    "RunnerConfig",
    "UploadLocation",
    "AdapterCapabilities",
    "AdapterExecutionMetadata",
    "AdapterFactory",
    "AdapterResult",
    "AssetDescriptor",
    "BuildContext",
    "BuildResult",
    "CancelDisposition",
    "CaseContext",
    "CaseInput",
    "CaseRef",
    "EvidenceSource",
    "EvolveTargetRef",
    "fetch_runner_config",
    "initialize",
    "load_integration",
    "run_integration",
]
