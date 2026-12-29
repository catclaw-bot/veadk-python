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

"""Private host identity; an unrelated PID or a different machine never proves ownership."""

import hashlib
import os
import platform
import plistlib
import subprocess
from functools import lru_cache
from pathlib import Path


def _command(arguments):
    try:
        result = subprocess.run(
            arguments,
            capture_output=True,
            check=False,
            timeout=2,
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
        )
        return result.stdout if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


@lru_cache(maxsize=1)
def _scope():
    try:
        system = platform.system()
        if system == "Linux":
            machine = Path("/etc/machine-id").read_text().strip()
            namespace = os.readlink("/proc/self/ns/pid")
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        elif system == "Darwin":
            raw = _command(
                ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice", "-a"]
            )
            machine = plistlib.loads(raw)[0]["IOPlatformUUID"] if raw else ""
            raw_boot = _command(["/usr/sbin/sysctl", "-n", "kern.boottime"])
            boot = raw_boot.decode().strip() if raw_boot else ""
            namespace = "native"
        else:
            return None
        if not machine or not boot:
            return None
        return {
            "machine": hashlib.sha256(machine.encode()).hexdigest(),
            "boot": boot,
            "namespace": namespace,
        }
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        plistlib.InvalidFileException,
    ):
        return None


def _started(pid):
    if platform.system() == "Linux":
        try:
            # /proc stat field 22: ticks since this boot; comm can contain spaces/parentheses.
            tail = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return tail[19] if tail[19].isdigit() else None
        except (OSError, IndexError):
            return None
    raw = _command(["/bin/ps", "-p", str(pid), "-o", "lstart="])
    return raw.decode().strip() if raw else None


def host_record(pid, host_id):
    """JSON journal identity; unavailable OS facts stay unknown, never synthesized."""
    return {
        "pid": pid,
        "hostId": host_id,
        "scope": _scope(),
        "startedAt": _started(pid),
    }


def host_presence(record):
    """Only the same OS/PID namespace can establish that the original process ended."""
    if not isinstance(record, dict):
        return "UNVERIFIED"
    if record.get("closed") is True:
        return "ABSENT"
    scope, old = _scope(), record.get("scope")
    if not scope or not isinstance(old, dict) or scope["machine"] != old.get("machine"):
        return "UNVERIFIED"
    if scope["boot"] != old.get("boot"):
        return "ABSENT"
    if scope.get("namespace") != old.get("namespace"):
        return "UNVERIFIED"
    pid = record.get("pid")
    if type(pid) is not int or pid <= 0 or not record.get("startedAt"):
        return "UNVERIFIED"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "ABSENT"
    except (PermissionError, OSError):
        return "UNVERIFIED"
    started = _started(pid)
    if started and started != record["startedAt"]:
        return "ABSENT"  # PID now belongs to another process; never signal it.
    return "UNVERIFIED"
