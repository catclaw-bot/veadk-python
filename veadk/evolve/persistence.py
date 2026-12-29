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

"""Single-writer, checksummed commit journal and durable execution outbox."""

import os
import threading
from pathlib import Path

from ._io import digest, json_bytes, strict_json
from .errors import FactConflict, LocalStateCorrupt


class LocalStateStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.directory / "journal.jsonl"
        self._records = {}
        self._sequence = 0
        self._failed = False
        self._lock = threading.RLock()
        self._recover()
        version = self.get("stateFormat", {}).get("version", 1)
        if type(version) is not int or version not in {1, 2}:
            raise LocalStateCorrupt("UnsupportedLocalStateFormat")
        if version != 2:
            self.commit({"stateFormat": {"version": 2, "migratedFrom": 1}})

    def _recover(self):
        if not self.path.exists():
            return
        if self.path.is_symlink():
            raise LocalStateCorrupt("JournalSymbolicLink")
        valid_length = 0
        with self.path.open("rb") as stream:
            while line := stream.readline(8 * 1024**2 + 1):
                if len(line) > 8 * 1024**2:
                    raise LocalStateCorrupt("JournalRecordLimit")
                if not line.endswith(b"\n"):
                    break
                try:
                    record = strict_json(line)
                    checksum = record.pop("checksum")
                    if (
                        digest(json_bytes(record)) != checksum
                        or record["sequence"] != self._sequence + 1
                    ):
                        raise ValueError("JournalChecksumOrSequence")
                    for key, value in record["changes"].items():
                        self._records[key] = value
                    self._sequence = record["sequence"]
                except (ValueError, TypeError, KeyError) as exc:
                    raise LocalStateCorrupt("JournalCommitCorrupt") from exc
                valid_length += len(line)
        if self.path.stat().st_size != valid_length:
            with self.path.open("r+b") as stream:
                stream.truncate(valid_length)
                stream.flush()
                os.fsync(stream.fileno())

    def get(self, key, default=None):
        with self._lock:
            value = self._records.get(key, default)
            return strict_json(json_bytes(value))

    def records(self, prefix):
        with self._lock:
            return {
                key: strict_json(json_bytes(value))
                for key, value in self._records.items()
                if key.startswith(prefix) and value is not None
            }

    def commit(self, changes):
        with self._lock:
            if self._failed:
                raise LocalStateCorrupt("JournalRequiresRestart")
            clean = strict_json(json_bytes(changes))
            body = {"sequence": self._sequence + 1, "changes": clean}
            body["checksum"] = digest(json_bytes(body))
            raw = json_bytes(body) + b"\n"
            if len(raw) > 8 * 1024**2:
                raise LocalStateCorrupt("JournalRecordLimit")
            fd = os.open(
                self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600
            )
            try:
                with os.fdopen(fd, "ab") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            except BaseException:
                # A failed commit must not be followed by additional writes in this process.
                self._failed = True
                raise LocalStateCorrupt("JournalCommitFailed") from None
            directory = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(directory)
            except BaseException:
                self._failed = True
                raise LocalStateCorrupt("JournalDirectoryCommitFailed") from None
            finally:
                os.close(directory)
            self._sequence += 1
            self._records.update(clean)

    def save_report(self, fact, *, task=None, additional_changes=None):
        """A report ID identifies immutable facts, regardless of the uploader Session."""
        with self._lock:
            report_id = fact["reportId"]
            key = "report/" + report_id
            old = self.get(key)
            if old is not None:
                if old["fact"] != fact:
                    raise FactConflict("ReportIdHasDifferentFacts")
                return report_id
            original = task or self.get("task/" + fact["attemptId"], {})
            task_type = original.get("task", {}).get("taskType")
            changes = {
                key: {
                    "fact": fact,
                    "acked": False,
                    **({"taskType": task_type, "wireVersion": 1} if task_type else {}),
                }
            }
            changes.update(additional_changes or {})
            if task is not None:
                changes["task/" + fact["attemptId"]] = task
            self.commit(changes)
            return report_id

    def acknowledge(self, report_id):
        with self._lock:
            key = "report/" + report_id
            report = self.get(key)
            if report is None:
                raise FactConflict("UnknownReportAcknowledgement")
            if not report["acked"]:
                report["acked"] = True
                self.commit({key: report})

    def pending_reports(self):
        records = [
            item for item in self.records("report/").values() if not item["acked"]
        ]
        return sorted(records, key=lambda item: item["fact"]["state"] == "RUNNING")
