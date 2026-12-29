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

collect_ignore_glob = (
    ["test_*.py"]
    if (
        sys.version_info[:2] != (3, 12)
        or sys.platform not in {"darwin", "linux"}
        or find_spec("watchfiles") is None
    )
    else []
)


if not collect_ignore_glob:
    from .test_runtime import execution as execution
