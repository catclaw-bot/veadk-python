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

"""Classified SDK errors; messages must never include credentials or case bodies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GatewayErrorDetail:
    field: str
    reason: str


class EvolveError(Exception):
    code = "EvolveError"


class ConfigurationError(EvolveError):
    code = "ConfigurationError"


class CredentialsUnavailable(ConfigurationError):
    code = "CredentialsUnavailable"


class CredentialsExpired(CredentialsUnavailable):
    code = "CredentialsExpired"


class ProtocolError(EvolveError):
    code = "ProtocolError"


class GatewayError(EvolveError):
    def __init__(
        self,
        code: str,
        *,
        request_id: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
        outcome: str = "rejected",
        details: tuple[GatewayErrorDetail, ...] = (),
        action: str | None = None,
    ):
        self.code = code
        self.request_id = request_id
        self.status_code = status_code
        self.retryable = retryable
        self.outcome = outcome
        self.action = action
        self.details = details
        super().__init__(code)


class TransportError(EvolveError):
    code = "TransportError"

    def __init__(
        self,
        code="GatewayRequestUnconfirmed",
        *,
        request_id=None,
        status_code=None,
        action=None,
    ):
        self.action = action
        self.request_id = request_id
        self.status_code = status_code
        self.outcome = "unknown"
        self.retryable = True
        super().__init__(code)


class WorkspaceError(EvolveError):
    code = "WorkspaceError"


class LocalStateCorrupt(EvolveError):
    code = "LocalStateCorrupt"


class FactConflict(EvolveError):
    code = "FactConflict"


class AdapterBuildError(EvolveError):
    code = "AdapterBuildError"


class AdapterRunError(EvolveError):
    code = "AdapterRunError"

    def __init__(
        self,
        message="AdapterRunError",
        *,
        execution_details=None,
        diagnostics_captured=False,
        rollout_failure_info=None,
    ):
        # Controlled JSON diagnostics from the child, distinct from transport error metadata.
        self.execution_details = execution_details
        self.rollout_failure_info = rollout_failure_info
        self.diagnostics_captured = diagnostics_captured
        super().__init__(message)


class EvidenceMissingError(EvolveError):
    code = "EvidenceMissingError"


class TrajectoryConversionError(EvolveError):
    code = "TrajectoryConversionError"


class TrajectoryIncompleteError(TrajectoryConversionError):
    code = "TrajectoryIncompleteError"


class AmbiguousTraceError(TrajectoryConversionError):
    code = "AmbiguousTraceError"


class ExecutionBlocked(EvolveError):
    code = "ExecutionBlocked"


class RetryWindowExpired(ExecutionBlocked):
    code = "RetryWindowExpired"


class ExecutionTimeout(EvolveError):
    code = "ExecutionTimeout"


class ExecutionUnverified(EvolveError):
    code = "ExecutionUnverified"

    def __init__(self, reason="ExecutionUnverified", *, task=None):
        # Only closed SDK reasons and opaque identities are safe for ordinary logs.
        import re

        allowed = {
            "PreviousAttemptNeedsReconciliation",
            "ConflictingRunBindingIdentity",
            "InvalidReconciliationIdentity",
            "CompletedRolloutCheckpointInvalid",
            "OriginalTaskQueryUnavailable",
            "CompletedRolloutFactConflict",
            "OriginalTaskIdentityMismatch",
        }
        self.reason_code = (
            reason if isinstance(reason, str) and reason in allowed else None
        )
        task = task if isinstance(task, dict) else {}
        attempt = task.get("attempt") if isinstance(task.get("attempt"), dict) else {}
        for name, value in {
            "run_id": task.get("runId"),
            "task_id": task.get("agentTaskId"),
            "attempt_id": attempt.get("attemptId"),
            "origin_session_id": attempt.get("sessionId"),
        }.items():
            setattr(
                self,
                name,
                value
                if isinstance(value, str)
                and re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value)
                else None,
            )
        super().__init__(reason)
