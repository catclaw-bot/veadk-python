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

"""Bounded private filesystem and strict JSON helpers."""

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from .errors import ConfigurationError, WorkspaceError


def thaw(value):
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(item) for item in value]
    return value


def json_bytes(value) -> bytes:
    return json.dumps(
        thaw(value),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def strict_json(value: str | bytes):
    def pairs(items):
        out = {}
        for key, item in items:
            if key in out:
                raise ValueError("DuplicateJSONKey")
            out[key] = item
        return out

    def bad_constant(_value):
        raise ValueError("NonFiniteJSON")

    return json.loads(value, object_pairs_hook=pairs, parse_constant=bad_constant)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise WorkspaceError("InvalidRelativePath")
    if value.startswith("/") or any(p in {"", ".", ".."} for p in value.split("/")):
        raise WorkspaceError("InvalidRelativePath")
    if len(value.encode()) > 1024 or len(value.split("/")) > 32:
        raise WorkspaceError("PathLimit")
    if PurePosixPath(value).as_posix() != value:
        raise WorkspaceError("InvalidRelativePath")
    return value


def safe_key(value: str) -> str:
    return digest(value.encode())


def checked_file(path: Path, *, limit: int, root: Path | None = None) -> bytes:
    path = Path(path)
    if root is not None:
        root = root.resolve(strict=True)
        try:
            relative = path.absolute().relative_to(root)
        except ValueError as exc:
            raise WorkspaceError("FileOutsideRoot") from exc
        current = root
        for item in relative.parts:
            current /= item
            if current.is_symlink():
                raise WorkspaceError("SymbolicLinkRejected")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise WorkspaceError("FileTypeOrSizeRejected")
        data = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    current = path.lstat()

    def identity(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    if (
        len(data) > limit
        or identity(before) != identity(after)
        or identity(after) != identity(current)
    ):
        raise WorkspaceError("FileChangedDuringRead")
    return data


def atomic_write(path: Path, data: bytes, *, overwrite: bool = True):
    path = Path(path)
    if path.is_symlink():
        raise WorkspaceError("SymbolicLinkRejected")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=".evolve-", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.chmod(temp, 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temp, path)
        else:
            os.link(temp, path)  # Atomic no-clobber publication on the same filesystem.
            temp.unlink()
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


def nonempty(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{label} must be a nonempty string")
    return value


def sha256_string(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise WorkspaceError("InvalidSHA256")
    return value
