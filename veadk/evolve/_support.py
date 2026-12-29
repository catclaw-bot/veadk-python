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

import sys
from importlib.util import find_spec

from .errors import ConfigurationError

UNSUPPORTED_ENVIRONMENT = "Evolve requires Python 3.12 on macOS or Linux."


def require_runtime():
    if sys.version_info[:2] != (3, 12) or sys.platform not in {"darwin", "linux"}:
        raise ConfigurationError(UNSUPPORTED_ENVIRONMENT)
    if find_spec("watchfiles") is None:
        raise ConfigurationError(
            "Install 'veadk-python[evolve]' in the Agent's Python environment."
        )
