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

"""Process-local credentials for the RSI Runner and TOS."""

import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from veadk.utils.cloud_provider import (
    CloudProvider,
    DEFAULT_CLOUD_PROVIDER,
    cloud_provider_from_env,
    normalize_cloud_provider,
)

from ._io import checked_file, strict_json
from .errors import (
    ConfigurationError,
    CredentialsExpired,
    CredentialsUnavailable,
    WorkspaceError,
)


def gateway_credentials(endpoint: str):
    """Bind default credentials to the Gateway, never the registered TOS region."""
    host = (urlsplit(endpoint).hostname or "").removesuffix(".")
    selectors = [
        value
        for name in ("AGENTKIT_CLOUD_PROVIDER", "CLOUD_PROVIDER")
        if (value := os.getenv(name))
    ]
    try:
        provider = cloud_provider_from_env()
        selected = {normalize_cloud_provider(value) for value in selectors}
    except ValueError:
        raise ConfigurationError("Unsupported Evolve cloud provider.") from None
    if len(selected) > 1:
        raise ConfigurationError("Conflicting Evolve cloud provider settings.")
    endpoint_provider: CloudProvider | None = None
    if host == "byteplusapi.com" or host.endswith(".byteplusapi.com"):
        endpoint_provider = "byteplus"
    elif host == "volcengineapi.com" or host.endswith(".volcengineapi.com"):
        endpoint_provider = "volcengine"
    if selected and endpoint_provider and provider != endpoint_provider:
        raise ConfigurationError(
            "The cloud provider does not match the Gateway endpoint."
        )
    return partial(environment_credentials, endpoint_provider or provider)


def environment_credentials(
    provider: CloudProvider = DEFAULT_CLOUD_PROVIDER,
) -> tuple[str, str, str]:
    """Read only this provider's explicit rotating file or AK/SK/STS environment."""
    prefix = provider.upper()
    path = os.environ.get(f"{prefix}_CREDENTIALS_FILE")
    if path is not None:
        try:
            value = strict_json(checked_file(Path(path).expanduser(), limit=64 * 1024))
            if not isinstance(value, dict) or set(value) - {
                "accessKey",
                "secretKey",
                "sessionToken",
                "expiresAt",
            }:
                raise ValueError
            ak, sk = value["accessKey"], value["secretKey"]
            token = value.get("sessionToken", "")
            if not all(isinstance(key, str) and key.strip() for key in (ak, sk)):
                raise ValueError
            if not isinstance(token, str) or (token and not token.strip()):
                raise ValueError
            if "expiresAt" in value:
                raw_expiry = value["expiresAt"]
                if not isinstance(raw_expiry, str):
                    raise ValueError
                expiry = datetime.fromisoformat(raw_expiry.replace("Z", "+00:00"))
                if expiry.tzinfo is None:
                    raise ValueError
                if expiry <= datetime.now(timezone.utc):
                    raise CredentialsExpired("CredentialsExpired")
            return ak, sk, token
        except (KeyError, OSError, ValueError, WorkspaceError, RuntimeError):
            # Never fall back to stale environment credentials or expose file details.
            raise CredentialsUnavailable("CredentialsUnavailable") from None

    ak = os.environ.get(f"{prefix}_ACCESS_KEY", "")
    sk = os.environ.get(f"{prefix}_SECRET_KEY", "")
    token = os.environ.get(f"{prefix}_SESSION_TOKEN", "")
    if not ak.strip() or not sk.strip() or (token and not token.strip()):
        raise CredentialsUnavailable(
            f"Configure {prefix}_ACCESS_KEY and {prefix}_SECRET_KEY with optional "
            f"{prefix}_SESSION_TOKEN, or set {prefix}_CREDENTIALS_FILE."
        )
    return ak, sk, token
