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

"""Source asset display labels, independent of immutable server version identities."""

import re
import unicodedata

from .errors import ProtocolError


def normalize_asset_version(value):
    if not isinstance(value, str) or any(
        unicodedata.category(char) == "Cc" for char in value
    ):
        raise ProtocolError("InvalidAssetVersion")
    value = value.strip()
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ProtocolError("InvalidAssetVersion") from error
    if not 1 <= size <= 128:
        raise ProtocolError("InvalidAssetVersion")
    if value.startswith("sha256:") and not re.fullmatch(r"sha256:[0-9a-f]{12}", value):
        raise ProtocolError("InvalidAssetVersion")
    return value
