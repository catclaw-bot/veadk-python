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

"""Validated runtime configuration. No credentials are stored in RunnerConfig."""

import os
import platform
import re
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from ._io import nonempty, safe_path, strict_json
from ._version import API_VERSION
from .errors import ConfigurationError


@dataclass(frozen=True)
class UploadLocation:
    tos_account_id: str
    region: str
    bucket: str
    key_prefix: str

    def __post_init__(self):
        for item in fields(self):
            nonempty(getattr(self, item.name), item.name)
        if not self.bucket.startswith("agentkit-platform-"):
            raise ConfigurationError("bucket must start with agentkit-platform-")
        object.__setattr__(self, "key_prefix", self.key_prefix.rstrip("/"))
        safe_path(self.key_prefix)

    def to_dict(self):
        return {
            "tosAccountId": self.tos_account_id,
            "region": self.region,
            "bucket": self.bucket,
            "keyPrefix": self.key_prefix,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {
            "tosAccountId",
            "region",
            "bucket",
            "keyPrefix",
        }:
            raise ConfigurationError("Invalid UploadLocation")
        return cls(
            value["tosAccountId"], value["region"], value["bucket"], value["keyPrefix"]
        )


@dataclass(frozen=True, kw_only=True)
class GatewayConfig:
    """Connection settings usable before the Agent's upload location is known."""

    workspace_id: str
    endpoint: str = "https://agentkit.cn-beijing.volcengineapi.com"
    region: str = "cn-beijing"
    gateway_service: str = "agentkit"
    api_version: str = API_VERSION
    http_timeout_seconds: float = 10
    gateway_request_limit_bytes: int = 7 * 1024**2

    def __post_init__(self):
        for key in (
            "workspace_id",
            "endpoint",
            "region",
            "gateway_service",
            "api_version",
        ):
            nonempty(getattr(self, key), key)
        url = urlsplit(self.endpoint)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.path not in ("", "/")
        ):
            raise ConfigurationError("endpoint must be an HTTPS origin")
        object.__setattr__(self, "endpoint", self.endpoint.rstrip("/"))
        if self.api_version != API_VERSION:
            raise ConfigurationError("api_version must be 2026-10-30")
        if (
            isinstance(self.http_timeout_seconds, bool)
            or not isinstance(self.http_timeout_seconds, (int, float))
            or not 0 < self.http_timeout_seconds < float("inf")
        ):
            raise ConfigurationError("invalid http_timeout_seconds")
        if (
            type(self.gateway_request_limit_bytes) is not int
            or not 1 <= self.gateway_request_limit_bytes <= 7 * 1024**2
        ):
            raise ConfigurationError(
                "gateway_request_limit_bytes must be within 1..7340032"
            )


@dataclass(frozen=True, kw_only=True)
class RunnerConfig(GatewayConfig):
    agent_id: str
    upload_location: UploadLocation
    framework: str = "CUSTOM"
    workspace_path: Path = Path("./agent-workspace")
    runner_name: str = platform.node() or "local-runner"
    heartbeat_interval_seconds: float = 15
    session_timeout_seconds: float = 60
    workspace_sync_debounce_seconds: float = 1
    workspace_rescan_interval_seconds: float = 30
    execution_poll_interval_seconds: float = 2
    control_poll_interval_seconds: float = 2
    max_concurrency: int = 1
    shutdown_grace_seconds: float = 30

    def __post_init__(self):
        super().__post_init__()
        for key in ("agent_id", "framework", "runner_name"):
            nonempty(getattr(self, key), key)
        if self.framework not in {"CUSTOM", "VEADK"}:
            raise ConfigurationError("framework must be CUSTOM or VEADK")
        if not isinstance(self.upload_location, UploadLocation):
            raise ConfigurationError("upload_location is required")
        if not str(self.workspace_path).strip():
            raise ConfigurationError("workspace_path must not be empty")
        object.__setattr__(
            self, "workspace_path", Path(self.workspace_path).expanduser().absolute()
        )
        if ".rsi" in self.workspace_path.parts:
            raise ConfigurationError(
                "workspace_path must not be an internal runtime directory"
            )
        if isinstance(self.max_concurrency, bool) or self.max_concurrency != 1:
            raise ConfigurationError("version 0.1 supports max_concurrency=1")
        for item in fields(self):
            if item.name.endswith("_seconds"):
                number = getattr(self, item.name)
                minimum = 0 if item.name == "shutdown_grace_seconds" else 0.000001
                if (
                    isinstance(number, bool)
                    or not isinstance(number, (int, float))
                    or not minimum <= number < float("inf")
                ):
                    raise ConfigurationError(f"invalid {item.name}")
        if self.heartbeat_interval_seconds >= self.session_timeout_seconds:
            raise ConfigurationError("heartbeat interval must be below session timeout")

    @classmethod
    def _environment(cls, prefix):
        result = {}
        upload = {}
        aliases = {
            "TOS_ACCOUNT_ID": "tosAccountId",
            "TOS_REGION": "region",
            "TOS_BUCKET": "bucket",
            "TOS_KEY_PREFIX": "keyPrefix",
        }
        for name, target in aliases.items():
            if prefix + name in os.environ:
                upload[target] = os.environ[prefix + name]
        if upload:
            result["upload_location"] = upload
        for item in fields(cls):
            if item.name == "upload_location":
                continue
            key = prefix + item.name.upper()
            if key in os.environ:
                value = os.environ[key]
                if item.name.endswith("_seconds"):
                    try:
                        value = float(value)
                    except ValueError as exc:
                        raise ConfigurationError(f"invalid {key}") from exc
                elif item.name == "max_concurrency" or item.name.endswith("_bytes"):
                    try:
                        value = int(value)
                    except ValueError as exc:
                        raise ConfigurationError(f"invalid {key}") from exc
                result[item.name] = value
        return result

    @classmethod
    def _build(cls, values, overrides):
        values = dict(values)
        if "upload_location" in overrides:
            values["upload_location"] = overrides["upload_location"]
        values.update(overrides)
        if isinstance(values.get("upload_location"), dict):
            values["upload_location"] = UploadLocation.from_dict(
                values["upload_location"]
            )
        try:
            return cls(**values)
        except TypeError as exc:
            raise ConfigurationError("missing or unknown configuration fields") from exc

    @classmethod
    def from_env(cls, *, env_prefix="EVOLVE_", **overrides):
        return cls._build(cls._environment(env_prefix), overrides)

    @classmethod
    def from_file(cls, path, *, apply_env=True, **overrides):
        path = Path(path)
        try:
            raw = (
                strict_json(path.read_text())
                if path.suffix == ".json"
                else yaml.safe_load(path.read_text())
            )
            if not isinstance(raw, dict):
                raise ConfigurationError("configuration must be an object")
            names = {
                re.sub(r"_([a-z])", lambda m: m[1].upper(), f.name): f.name
                for f in fields(cls)
            }
            if set(raw) - set(names):
                raise ConfigurationError("unknown configuration fields")
            values = {names[key]: value for key, value in raw.items()}
            if apply_env:
                env = cls._environment("EVOLVE_")
                if isinstance(values.get("upload_location"), dict) and isinstance(
                    env.get("upload_location"), dict
                ):
                    env["upload_location"] = (
                        values["upload_location"] | env["upload_location"]
                    )
                values.update(env)
            return cls._build(values, overrides)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ConfigurationError("invalid configuration file") from exc
