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

"""Freeze Case evidence before validating and uploading the exact same bytes."""

from pathlib import Path

from ._io import atomic_write, checked_file, safe_key, safe_path, strict_json
from .errors import (
    EvidenceMissingError,
    TrajectoryConversionError,
    TrajectoryIncompleteError,
    WorkspaceError,
)
from .models import EvidenceSource
from .trajectory import TrajectoryBinding, validate_atif


class EvidencePipeline:
    def __init__(self, objects):
        self.objects = objects

    async def collect(self, context, trajectory, artifacts):
        # The gateway authorizes the original Run ID in tenant object keys.
        # Hashes remain appropriate for local filenames and attempt subfolders.
        run_id = safe_path(context.run_id)
        if "/" in run_id:
            raise WorkspaceError("InvalidRunPathSegment")
        if context.require_trajectory and trajectory is None:
            raise EvidenceMissingError("RequiredTrajectoryMissing")
        if not isinstance(artifacts, (tuple, list)):
            raise EvidenceMissingError("ArtifactsMustBeACollection")
        sources = ([] if trajectory is None else [trajectory]) + list(artifacts)
        names, total, frozen = set(), 0, []
        for source in sources:
            if not isinstance(source, EvidenceSource) or source.name in names:
                raise EvidenceMissingError("InvalidOrDuplicateEvidenceName")
            names.add(source.name)
            data = (
                source.data
                if source.data is not None
                else checked_file(
                    source.path,
                    limit=64 * 1024**2,
                    root=context.case_dir,
                )
            )
            total += len(data)
            if len(data) > 64 * 1024**2 or total > 256 * 1024**2:
                raise EvidenceMissingError("EvidenceByteLimit")
            private = Path(context.case_dir) / "frozen-evidence" / safe_key(source.name)
            if private.exists():
                if (
                    checked_file(private, limit=64 * 1024**2, root=context.case_dir)
                    != data
                ):
                    raise EvidenceMissingError("EvidenceChangedAfterFreeze")
            else:
                atomic_write(private, data, overwrite=False)
            frozen.append((source, data))
        if trajectory is not None:
            value = strict_json(frozen[0][1])
            if not validate_atif(value).valid:
                raise TrajectoryConversionError("InvalidATIFEvidence")
            extra = value.get("extra") or {}
            if context.require_trajectory and (
                extra.get("quality") in {"Partial", "Insufficient"}
                or extra.get("source_completeness") == "Partial"
            ):
                raise TrajectoryIncompleteError("RequiredTrajectoryIncomplete")
            if "binding" in extra:
                from dataclasses import asdict

                if extra["binding"] != asdict(TrajectoryBinding.from_context(context)):
                    raise TrajectoryConversionError("TrajectoryBindingMismatch")
        refs = [
            await self.objects.put(
                data,
                namespace=f"runs/{run_id}/evidence/{safe_key(context.attempt_id)}",
                media_type=source.media_type,
            )
            for source, data in frozen
        ]
        return (
            refs[0] if trajectory is not None else None,
            refs[1:] if trajectory is not None else refs,
        )
