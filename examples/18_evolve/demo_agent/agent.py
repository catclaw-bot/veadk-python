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

from pathlib import Path

from google.adk.skills import load_skill_from_dir
from google.adk.tools.skill_toolset import SkillToolset

from veadk import Agent


def create_agent() -> Agent:
    """Build a fresh Agent; Evolve replaces this SkillToolset with frozen Skills."""
    path = Path(__file__).resolve().parents[1] / "skills" / "support-triage"
    skill = load_skill_from_dir(path)
    return Agent(
        name="support_triage",
        instruction="Load the support-triage Skill before categorizing a support request.",
        tools=[SkillToolset(skills=[skill])],
    )
