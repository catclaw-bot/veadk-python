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

"""Closed execution semantics for control-plane-authorized Case successors."""

from collections.abc import Mapping


def replay_contract_valid(value):
    return (
        isinstance(value, Mapping)
        and set(value) == {"mode", "contractId"}
        and isinstance(value["mode"], str)
        and value["mode"] in {"READ_ONLY", "IDEMPOTENT_TOOLS"}
        and isinstance(value["contractId"], str)
        and bool(value["contractId"].strip())
    )


def normalize_failure_info(value):
    required = {
        "stage",
        "category",
        "executionSettled",
        "safeToReplay",
        "instanceReusable",
    }
    if (
        not isinstance(value, Mapping)
        or not required <= set(value)
        or set(value) - required - {"retryAfterSeconds"}
    ):
        return None
    if type(value["stage"]) is not str or type(value["category"]) is not str:
        return None
    if value["stage"] not in {"INPUT", "INFERENCE", "COLLECT", "UPLOAD"} or value[
        "category"
    ] not in {
        "RATE_LIMITED",
        "TRANSIENT_DEPENDENCY",
        "EXECUTION_TIMEOUT",
        "NON_RETRYABLE",
        "EXECUTION_UNKNOWN",
    }:
        return None
    flags = (
        value["executionSettled"],
        value["safeToReplay"],
        value["instanceReusable"],
    )
    if any(type(flag) is not bool for flag in flags):
        return None
    if "retryAfterSeconds" in value and (
        type(value["retryAfterSeconds"]) is not int
        or not 0 <= value["retryAfterSeconds"] <= 3600
    ):
        return None
    if value["category"] == "EXECUTION_UNKNOWN" and any(flags):
        return None
    return dict(value)


def failure_retryable(value):
    value = normalize_failure_info(value)
    return bool(
        value
        and value["stage"] == "INFERENCE"
        and value["category"]
        in {"RATE_LIMITED", "TRANSIENT_DEPENDENCY", "EXECUTION_TIMEOUT"}
        and value["executionSettled"]
        and value["safeToReplay"]
        and value["instanceReusable"]
    )
