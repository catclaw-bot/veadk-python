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

"""Framework-independent public values. Agent objects never leave their host process."""

import asyncio
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, TypeVar

from ._io import json_bytes, nonempty, safe_path, thaw
from ._version import SDK_VERSION
from .errors import ConfigurationError, EvidenceMissingError, ProtocolError

AgentT = TypeVar("AgentT")


class FrozenJSON(Mapping):
    """A pickleable, recursively immutable JSON object for spawn IPC."""

    def __init__(self, value=()):
        self._items = tuple((key, freeze(item)) for key, item in dict(value).items())

    def __getitem__(self, key):
        for name, value in self._items:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (key for key, _ in self._items)

    def __len__(self):
        return len(self._items)


def freeze(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ConfigurationError("JSON object keys must be strings")
        return FrozenJSON(value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise ConfigurationError("value is not JSON")
    json_bytes(value)
    return value


@dataclass(frozen=True)
class AdapterCapabilities:
    supports_workspace_build: bool = False
    supports_skill_update: bool = False
    supports_case_isolation: bool = False
    supports_cancel: bool = False
    max_concurrency: int = 1
    supports_rollout_retry: bool = (
        False  # SDK/Adapter understand Case replay; legacy default false.
    )

    def __post_init__(self):
        for name in (
            "supports_workspace_build",
            "supports_skill_update",
            "supports_case_isolation",
            "supports_cancel",
            "supports_rollout_retry",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError("capabilities must contain booleans")
        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or self.max_concurrency < 1
        ):
            raise ConfigurationError("max_concurrency must be a positive integer")

    def to_dict(self):
        return {
            **({"supportsRolloutRetry": True} if self.supports_rollout_retry else {}),
            "supportsWorkspaceBuild": self.supports_workspace_build,
            "supportsSkillUpdate": self.supports_skill_update,
            "supportsCaseIsolation": self.supports_case_isolation,
            "supportsCancel": self.supports_cancel,
            "maxConcurrency": self.max_concurrency,
        }


@dataclass(frozen=True)
class AssetDescriptor:
    asset_id: str
    name: str
    type: str
    relative_path: str
    optimizable: bool = True
    asset_version: str | None = (
        None  # Source display label; None preserves legacy snapshot bytes.
    )

    def __post_init__(self):
        nonempty(self.asset_id, "asset_id")
        nonempty(self.name, "asset name")
        safe_path(self.relative_path)
        if self.type != "SKILL" or not self.relative_path.startswith("skills/"):
            raise ProtocolError("UnsupportedAsset")
        if not isinstance(self.optimizable, bool):
            raise ProtocolError("InvalidOptimizable")
        if self.asset_version is not None:
            from .versions import normalize_asset_version

            object.__setattr__(
                self, "asset_version", normalize_asset_version(self.asset_version)
            )

    def to_dict(self):
        value = {
            "assetId": self.asset_id,
            "name": self.name,
            "type": self.type,
            "relativePath": self.relative_path,
            "optimizable": self.optimizable,
        }
        if self.asset_version is not None:
            value["assetVersion"] = self.asset_version
        return value

    @classmethod
    def from_dict(cls, value):
        required = {
            "assetId",
            "name",
            "type",
            "relativePath",
            "optimizable",
        }
        if (
            not isinstance(value, dict)
            or not required <= set(value)
            or set(value) - required - {"assetVersion"}
        ):
            raise ProtocolError("InvalidAssetDescriptor")
        if "assetVersion" in value:
            from .versions import normalize_asset_version

            normalize_asset_version(value["assetVersion"])
        return cls(
            value["assetId"],
            value["name"],
            value["type"],
            value["relativePath"],
            value["optimizable"],
            value.get("assetVersion"),
        )


@dataclass(frozen=True)
class EvolveTargetRef:
    agent_id: str
    target_type: str
    target_id: str
    revision_id: str

    def __post_init__(self):
        for key in ("agent_id", "target_id", "revision_id"):
            nonempty(getattr(self, key), key)
        if self.target_type != "SKILL":
            raise ProtocolError("UnsupportedTargetType")

    def to_dict(self):
        return {
            "agentId": self.agent_id,
            "targetType": self.target_type,
            "targetId": self.target_id,
            "revisionId": self.revision_id,
        }

    @classmethod
    def from_dict(cls, value):
        return cls(
            value["agentId"],
            value["targetType"],
            value["targetId"],
            value["revisionId"],
        )


@dataclass(frozen=True)
class CaseRef:
    case_id: str
    dataset: Mapping[str, str]
    source_item_id: str

    def __post_init__(self):
        nonempty(self.case_id, "case_id")
        nonempty(self.source_item_id, "source_item_id")
        if set(self.dataset) != {"datasetId", "versionId"}:
            raise ProtocolError("InvalidDatasetReference")
        for value in self.dataset.values():
            nonempty(value, "dataset reference")
        object.__setattr__(self, "dataset", freeze(self.dataset))

    def to_dict(self):
        return {
            "caseId": self.case_id,
            "dataset": thaw(self.dataset),
            "sourceItemId": self.source_item_id,
        }

    @classmethod
    def from_dict(cls, value):
        return cls(value["caseId"], value["dataset"], value["sourceItemId"])


@dataclass(frozen=True)
class CaseInput:
    case_ref: CaseRef
    data: Mapping[str, Any]
    # None denotes a historical request without a task-level selection; data is always the original row.
    target_input_field: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.data, Mapping):
            raise ProtocolError("CaseDataMustBeObject")
        object.__setattr__(self, "data", freeze(self.data))
        if self.target_input_field is not None:
            nonempty(self.target_input_field, "target_input_field")
            if self.target_input_field not in self.data:
                raise ProtocolError("TargetInputFieldMissing")

    @property
    def input(self):
        """Native JSON value selected by the task; defaults to input for direct Adapter use."""
        name = (
            self.target_input_field if self.target_input_field is not None else "input"
        )
        if name not in self.data:
            raise ProtocolError("TargetInputFieldMissing")
        return self.data[name]

    @classmethod
    def from_dict(cls, value, *, target_input_field=None):
        return cls(
            CaseRef.from_dict(value["caseRef"]),
            value["data"],
            target_input_field=target_input_field,
        )


@dataclass(frozen=True, kw_only=True)
class BuildContext:
    workspace: Path
    assets: tuple[AssetDescriptor, ...]
    target_asset: AssetDescriptor
    adapter_config: Mapping[str, Any]
    run_id: str
    binding_id: str
    binding_epoch: int
    target_ref: EvolveTargetRef
    activation_id: str
    build_generation: int
    deadline: float
    # BuildContext retains only a legacy shared selection; CaseContext is overridden by each Rollout split field.
    target_input_field: str | None = None
    cancel_event: asyncio.Event = field(
        default_factory=asyncio.Event, compare=False, repr=False
    )

    def __post_init__(self):
        object.__setattr__(self, "workspace", Path(self.workspace).absolute())
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "adapter_config", freeze(self.adapter_config))
        if self.target_input_field is not None:
            nonempty(self.target_input_field, "target_input_field")


@dataclass(frozen=True, kw_only=True)
class CaseContext(BuildContext):
    execution_id: str
    agent_task_id: str
    attempt_id: str
    phase_record_id: str | None
    case_ref: CaseRef
    case_dir: Path
    require_trajectory: bool = False
    logical_case_execution_id: str | None = (
        None  # Stable across attempts; nil on legacy tasks.
    )

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "case_dir", Path(self.case_dir).absolute())


@dataclass(frozen=True)
class AdapterExecutionMetadata:
    values: FrozenJSON

    @classmethod
    def from_dict(cls, values):
        keys = {
            "adapter",
            "framework",
            "agentCodeDigest",
            "model",
            "rolloutReplaySafety",
            "dependencies",
            "isolation",
            "limitations",
        }
        required = keys - {"agentCodeDigest", "model", "rolloutReplaySafety"}
        if (
            not isinstance(values, Mapping)
            or set(values) - keys
            or not required <= set(values)
        ):
            raise ConfigurationError("InvalidExecutionMetadataFields")
        if "rolloutReplaySafety" in values:
            from .retry import replay_contract_valid

            if not replay_contract_valid(values["rolloutReplaySafety"]):
                raise ConfigurationError("InvalidReplayContract")
        for section in ("adapter", "framework"):
            value = values[section]
            allowed = (
                {"name", "version", "codeDigest"}
                if section == "adapter"
                else {"name", "version"}
            )
            if (
                not isinstance(value, Mapping)
                or set(value) - allowed
                or not {"name", "version"} <= set(value)
            ):
                raise ConfigurationError("InvalidExecutionMetadataIdentity")
            for item in value.values():
                nonempty(item, "metadata identity")
        if "agentCodeDigest" in values:
            nonempty(values["agentCodeDigest"], "agentCodeDigest")
        if "model" in values:
            model = values["model"]
            if not isinstance(model, Mapping) or set(model) - {
                "provider",
                "name",
                "version",
                "configDigest",
            }:
                raise ConfigurationError("InvalidModelMetadata")
            for name in ("provider", "name", "configDigest"):
                nonempty(model.get(name), "model metadata")
        if not isinstance(values["dependencies"], (list, tuple)):
            raise ConfigurationError("InvalidDependencies")
        for dep in values["dependencies"]:
            if not isinstance(dep, Mapping) or set(dep) - {
                "name",
                "version",
                "contentDigest",
            }:
                raise ConfigurationError("InvalidDependency")
            for key in ("name", "version"):
                nonempty(dep.get(key), "dependency metadata")
        isolation = values["isolation"]
        if not isinstance(isolation, Mapping) or set(isolation) != {
            "caseSession",
            "mutableMemory",
            "externalState",
        }:
            raise ConfigurationError("InvalidIsolationMetadata")
        for item in isolation.values():
            nonempty(item, "isolation metadata")
        if not isinstance(values["limitations"], (list, tuple)) or not all(
            isinstance(v, str) for v in values["limitations"]
        ):
            raise ConfigurationError("InvalidLimitations")
        clean = thaw(values)
        clean["dependencies"].sort(key=lambda dep: (dep["name"], dep["version"]))
        if not values["adapter"].get("codeDigest") or not values.get("agentCodeDigest"):
            clean["limitations"].append(
                "Missing code digest; automatic restart recovery disabled"
            )
        return cls(freeze(clean))

    def to_dict(self):
        return {
            "schemaVersion": 1,
            "sdkVersion": SDK_VERSION,
            "pythonVersion": platform.python_version(),
            "platform": platform.platform(),
            **thaw(self.values),
        }


@dataclass(frozen=True)
class BuildResult(Generic[AgentT]):
    agent: AgentT
    metadata: AdapterExecutionMetadata


@dataclass(frozen=True)
class EvidenceSource:
    name: str
    media_type: str
    path: Path | None = None
    data: bytes | None = field(default=None, repr=False)

    def __post_init__(self):
        safe_path(self.name)
        nonempty(self.media_type, "media_type")
        if (self.path is None) == (self.data is None):
            raise EvidenceMissingError("Provide exactly one evidence source")
        if self.data is not None and not isinstance(self.data, bytes):
            raise EvidenceMissingError("Evidence data must be bytes")

    @classmethod
    def from_file(cls, path, *, name, media_type="application/octet-stream"):
        return cls(name, media_type, path=Path(path).absolute())

    @classmethod
    def from_bytes(cls, data, *, name, media_type="application/octet-stream"):
        return cls(name, media_type, data=data)


@dataclass(frozen=True)
class AdapterResult:
    output: str
    trajectory: EvidenceSource | None = None
    artifacts: Sequence[EvidenceSource] = ()

    def __post_init__(self):
        if not isinstance(self.output, str):
            raise ProtocolError("AdapterOutputMustBeString")
        object.__setattr__(self, "artifacts", tuple(self.artifacts))


class CancelDisposition(StrEnum):
    REQUESTED = "REQUESTED"
    UNSUPPORTED = "UNSUPPORTED"
    ALREADY_FINISHED = "ALREADY_FINISHED"


AdapterFactory = Callable[[], Any]
