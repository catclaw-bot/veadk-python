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

"""Generic integrations discover or explicitly select their immutable code identity."""

import json
import os
import py_compile
import sys
import uuid
from dataclasses import replace
from types import SimpleNamespace

import pytest

from veadk.evolve.code_identity import (
    RecoveryIdentity,
    _DeclaredImportFinder,
    code_files,
)
from veadk.evolve.errors import ConfigurationError
from veadk.evolve.integration import initialize, load_integration

from .test_runtime import config


@pytest.fixture(autouse=True)
def isolated_child_import_context(monkeypatch):
    # Direct probes execute a child-only factory in this process; restore its import/cwd state.
    monkeypatch.chdir(os.getcwd())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    original_finders = {id(finder) for finder in sys.meta_path}
    yield
    # Keep framework-installed distribution finders; only remove this probe's code guards.
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if not isinstance(finder, _DeclaredImportFinder)
        or id(finder) in original_finders
    ]
    for name in tuple(sys.modules):
        if name.startswith("recovery_"):
            del sys.modules[name]


def recovery_project(tmp_path):
    project = tmp_path / "business"
    package = project / ("recovery_" + uuid.uuid4().hex)
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "tools.py").write_text("VALUE = 'original'\n")
    (package / "agent.py").write_text(
        "from .tools import VALUE\ndef create_agent(*, skill_dirs):\n    return VALUE\n"
    )
    output = tmp_path / "runner"
    initialize(
        replace(config(tmp_path), framework="VEADK"),
        project_root=project,
        factory=f"{package.name}.agent:create_agent",
        output=output,
    )
    path = output / "integration.json"
    spec = json.loads(path.read_text())
    spec["schemaVersion"] = 1
    spec.pop("factoryFile")
    spec["recoveryCodePaths"] = [package.name]
    path.write_text(json.dumps(spec))
    return project, package, path


@pytest.mark.parametrize("schema_version", [1, 2])
def test_default_integration_generates_recovery_identity_without_extra_configuration(
    tmp_path, schema_version
):
    _, _, path = recovery_project(tmp_path)
    spec = json.loads(path.read_text())
    spec.pop("recoveryCodePaths")
    spec["schemaVersion"] = schema_version
    if schema_version == 2:
        spec["factoryFile"] = "rsi_factory.py"
    path.write_text(json.dumps(spec))
    _, factory = load_integration(path)
    adapter = factory()
    metadata = adapter.metadata_factory(None, None).to_dict()
    assert metadata.get("agentCodeDigest"), (
        "ordinary integrations must support restart without code-path flags"
    )
    assert metadata["adapter"].get("codeDigest")


def test_auto_scope_excludes_runtime_files_virtual_environments_and_secrets(tmp_path):
    project, package, path = recovery_project(tmp_path)
    runtime = project / "runner-workspace"
    runtime.mkdir()
    (runtime / "runtime.py").write_text("not business code")
    for name in (".rsi", "__pycache__", "dist", "build"):
        directory = project / name
        directory.mkdir()
        (directory / "generated.py").write_text("not business code")
    environment = project / "custom-python"
    environment.mkdir()
    (environment / "pyvenv.cfg").write_text("home = /fixture/python")
    (environment / "dependency.py").write_text("not business code")
    (project / ".env").write_text("STS=initial")
    (project / "credentials.json").write_text('{"sts":"initial"}')
    (project / "pyproject.toml").write_text('[project]\nname="fixture"\n')
    (project / "uv.lock").write_text("version = 1\n")
    identity = RecoveryIdentity(
        project, None, f"{package.name}.agent:create_agent", workspace_path=runtime
    )
    assert set(identity.files) == {
        f"{package.name}/__init__.py",
        f"{package.name}/agent.py",
        f"{package.name}/tools.py",
        "pyproject.toml",
        "uv.lock",
    }
    (runtime / "new-output.py").write_text("changed runtime output")
    (project / ".env").write_text("STS=refreshed")
    (project / "credentials.json").write_text('{"sts":"refreshed"}')
    identity.verify()
    (package / "new_tool.py").write_text("VALUE = 1\n")
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        identity.verify()


def test_auto_scope_supports_agent_project_as_its_own_persistent_workspace(tmp_path):
    project, package, _ = recovery_project(tmp_path)
    (project / ".rsi").mkdir()
    (project / ".rsi/restarted.py").write_text("runtime state")
    (project / "SKILL.md").write_text("original skill")
    identity = RecoveryIdentity(
        project, None, f"{package.name}.agent:create_agent", workspace_path=project
    )
    assert f"{package.name}/agent.py" in identity.files
    (project / ".rsi/restarted.py").write_text("restarted runtime state")
    (project / "SKILL.md").write_text("optimized skill")
    (project / "runner.log").write_text("new output")
    identity.verify(project / ".rsi/frozen-workspace")
    (package / "tools.py").write_text("VALUE = 'changed'\n")
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        identity.verify()


@pytest.mark.asyncio
async def test_auto_scope_covers_lazy_business_imports_without_listing_them(tmp_path):
    _, package, path = recovery_project(tmp_path)
    spec = json.loads(path.read_text())
    spec.pop("recoveryCodePaths")
    path.write_text(json.dumps(spec))
    (package / "lazy.py").write_text("VALUE = 'automatically discovered'\n")
    (package / "agent.py").write_text(
        "def create_agent(*, skill_dirs):\n    from .lazy import VALUE\n    return VALUE\n"
    )
    _, factory = load_integration(path)
    adapter = factory()
    assert (
        await adapter.agent_factory(
            SimpleNamespace(workspace=tmp_path / "runtime", assets=[])
        )
        == "automatically discovered"
    )


def test_declared_generic_code_has_real_digests_and_refuses_changed_loaded_code(
    tmp_path,
):
    _, package, path = recovery_project(tmp_path)
    try:
        _, factory = load_integration(path)
    except ConfigurationError as exc:
        pytest.fail(f"declared restart recovery configuration was rejected: {exc}")
    adapter = factory()
    original = adapter.metadata_factory(None, None).to_dict()
    assert len(original["agentCodeDigest"]) == 64
    assert len(original["adapter"]["codeDigest"]) == 64
    assert not any(
        "restart recovery disabled" in value for value in original["limitations"]
    )
    tool = package / "tools.py"
    os.utime(tool, (1, 1))
    assert adapter.metadata_factory(None, None).to_dict() == original
    tool.write_text("VALUE = 'modified'\n")
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        adapter.metadata_factory(None, None)


@pytest.mark.parametrize(
    "bad", [[], ["../outside"], ["/absolute"], ["missing"], [".env"]]
)
def test_invalid_declared_scope_is_rejected_before_import(tmp_path, bad):
    _, package, path = recovery_project(tmp_path)
    marker = tmp_path / "must-not-import"
    (package / "agent.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\ndef create_agent(*, skill_dirs): pass\n"
    )
    spec = json.loads(path.read_text())
    spec["recoveryCodePaths"] = bad
    path.write_text(json.dumps(spec))
    with pytest.raises(ConfigurationError):
        _, factory = load_integration(path)
        factory()
    assert not marker.exists()


def test_unlisted_business_import_is_rejected_before_module_executes(tmp_path):
    _, package, path = recovery_project(tmp_path)
    marker = tmp_path / "unlisted-module-executed"
    (package / "tools.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nVALUE = 'tool'\n"
    )
    spec = json.loads(path.read_text())
    spec["recoveryCodePaths"] = [
        f"{package.name}/__init__.py",
        f"{package.name}/agent.py",
    ]
    path.write_text(json.dumps(spec))
    _, factory = load_integration(path)
    with pytest.raises(ConfigurationError, match="RecoveryImportOutsideCodeScope"):
        factory()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_unlisted_lazy_import_is_rejected_during_agent_build(tmp_path):
    _, package, path = recovery_project(tmp_path)
    (package / "agent.py").write_text(
        "def create_agent(*, skill_dirs):\n    from .lazy import VALUE\n    return VALUE\n"
    )
    marker = tmp_path / "lazy-module-executed"
    (package / "lazy.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nVALUE = 'tool'\n"
    )
    spec = json.loads(path.read_text())
    spec["recoveryCodePaths"] = [
        f"{package.name}/__init__.py",
        f"{package.name}/agent.py",
    ]
    path.write_text(json.dumps(spec))
    _, factory = load_integration(path)
    adapter = factory()
    with pytest.raises(ConfigurationError, match="RecoveryImportOutsideCodeScope"):
        await adapter.agent_factory(
            SimpleNamespace(workspace=tmp_path / "runtime", assets=[])
        )
    assert not marker.exists()


def test_identity_ignores_location_mtime_and_path_order_but_detects_content(tmp_path):
    for name in ("one", "two"):
        root = tmp_path / name
        root.mkdir()
        (root / "agent.py").write_text("def build(): return 1\n")
        (root / "tools.py").write_text("VALUE = 1\n")
        (root / "rsi_factory.py").write_text("# editable wrapper\n")
    one = RecoveryIdentity(
        tmp_path / "one",
        ["tools.py", "agent.py"],
        "agent:build",
        wrapper_path=tmp_path / "one/rsi_factory.py",
    )
    os.utime(tmp_path / "two/agent.py", (1, 1))
    two = RecoveryIdentity(
        tmp_path / "two",
        ["agent.py", "tools.py"],
        "agent:build",
        wrapper_path=tmp_path / "two/rsi_factory.py",
    )
    assert one.agent_digest == two.agent_digest
    assert one.adapter_digest == two.adapter_digest
    (tmp_path / "two/tools.py").write_text("VALUE = 2\n")
    changed = RecoveryIdentity(
        tmp_path / "two",
        ["agent.py", "tools.py"],
        "agent:build",
        wrapper_path=tmp_path / "two/rsi_factory.py",
    )
    assert changed.agent_digest != one.agent_digest


def test_dependency_and_sdk_content_changes_are_verified(tmp_path, monkeypatch):
    import veadk.evolve.code_identity as identity_module

    root = tmp_path / "business"
    root.mkdir()
    (root / "agent.py").write_text("def build(): return 1\n")
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "runtime.py").write_text("VERSION = 1\n")
    monkeypatch.setattr(identity_module, "__file__", str(sdk / "code_identity.py"))
    monkeypatch.setattr(
        identity_module,
        "environment_versions",
        lambda: [{"name": "lib", "version": "1"}],
    )
    first = RecoveryIdentity(root, ["agent.py"], "agent:build")
    (sdk / "runtime.py").write_text("VERSION = 2\n")
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        first.verify()
    second = RecoveryIdentity(root, ["agent.py"], "agent:build")
    assert second.adapter_digest != first.adapter_digest
    monkeypatch.setattr(
        identity_module,
        "environment_versions",
        lambda: [{"name": "lib", "version": "2"}],
    )
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        second.verify()
    assert (
        RecoveryIdentity(root, ["agent.py"], "agent:build").agent_digest
        != second.agent_digest
    )


def test_links_and_bounded_file_scope_are_rejected(tmp_path, monkeypatch):
    import veadk.evolve.code_identity as identity_module

    (tmp_path / "agent.py").write_text("code")
    (tmp_path / "link.py").symlink_to(tmp_path / "agent.py")
    with pytest.raises(ConfigurationError, match="SymbolicLink"):
        code_files(tmp_path, ["link.py"])
    monkeypatch.setattr(identity_module, "MAX_CODE_FILE_BYTES", 2)
    with pytest.raises(ConfigurationError):
        code_files(tmp_path, ["agent.py"])


@pytest.mark.asyncio
async def test_verified_source_does_not_execute_stale_bytecode(tmp_path):
    _, package, path = recovery_project(tmp_path)
    tool = package / "tools.py"
    stamp = tool.stat().st_mtime_ns
    py_compile.compile(str(tool), doraise=True)
    tool.write_text("VALUE = 'modified'\n")
    os.utime(tool, ns=(stamp, stamp))
    _, factory = load_integration(path)
    adapter = factory()
    assert (
        await adapter.agent_factory(
            SimpleNamespace(workspace=tmp_path / "runtime", assets=[])
        )
        == "modified"
    )


def test_init_persists_declared_scope_without_importing_business_code(tmp_path):
    project, package, _ = recovery_project(tmp_path)
    marker = tmp_path / "factory-imported"
    (package / "agent.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    )
    output = tmp_path / "enabled-runner"
    initialize(
        replace(config(tmp_path), framework="VEADK"),
        project_root=project,
        factory=f"{package.name}.agent:create_agent",
        output=output,
        recovery_code_paths=[package.name],
    )
    assert json.loads((output / "integration.json").read_text())[
        "recoveryCodePaths"
    ] == [package.name]
    assert not marker.exists()


@pytest.mark.asyncio
async def test_managed_dependencies_in_project_venv_are_not_business_imports(
    tmp_path, monkeypatch
):
    import site

    project, package, path = recovery_project(tmp_path)
    packages = project / ".venv/lib/python3.12/site-packages"
    packages.mkdir(parents=True)
    vendor = "recovery_vendor_" + uuid.uuid4().hex
    (packages / f"{vendor}.py").write_text("VALUE = 'managed dependency'\n")
    metadata = packages / f"{vendor}-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {vendor}\nVersion: 1\n"
    )
    installed_roots = site.getsitepackages()
    monkeypatch.setattr(
        site, "getsitepackages", lambda: installed_roots + [str(packages)]
    )
    sys.path.insert(0, str(packages))
    (package / "agent.py").write_text(
        f"from {vendor} import VALUE\ndef create_agent(*, skill_dirs): return VALUE\n"
    )
    _, factory = load_integration(path)
    adapter = factory()
    assert (
        await adapter.agent_factory(
            SimpleNamespace(workspace=tmp_path / "runtime", assets=[])
        )
        == "managed dependency"
    )


def test_unmanaged_code_outside_project_is_not_mistaken_for_installed_dependency(
    tmp_path,
):
    _, package, path = recovery_project(tmp_path)
    external = tmp_path / "unmanaged"
    external.mkdir()
    name = "recovery_external_" + uuid.uuid4().hex
    marker = tmp_path / "external-imported"
    (external / f"{name}.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nVALUE = 'external'\n"
    )
    sys.path.insert(0, str(external))
    (package / "agent.py").write_text(
        f"from {name} import VALUE\ndef create_agent(*, skill_dirs): return VALUE\n"
    )
    _, factory = load_integration(path)
    with pytest.raises(ConfigurationError, match="RecoveryImportOutsideCodeScope"):
        factory()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_verified_packages_keep_standard_resource_loading(tmp_path):
    _, package, path = recovery_project(tmp_path)
    (package / "data.txt").write_text("declared configuration")
    (package / "agent.py").write_text(
        "from importlib.resources import files\n"
        "def create_agent(*, skill_dirs):\n    return files(__package__).joinpath('data.txt').read_text()\n"
    )
    _, factory = load_integration(path)
    adapter = factory()
    assert (
        await adapter.agent_factory(
            SimpleNamespace(workspace=tmp_path / "runtime", assets=[])
        )
        == "declared configuration"
    )


@pytest.mark.asyncio
async def test_code_change_during_factory_build_closes_created_instance(
    tmp_path, monkeypatch
):
    import veadk

    _, package, path = recovery_project(tmp_path)
    (package / "agent.py").write_text(
        "from pathlib import Path\nfrom types import SimpleNamespace\nNEW_AGENT = None\n"
        "def create_agent(*, skill_dirs):\n"
        "    global NEW_AGENT\n"
        "    NEW_AGENT = SimpleNamespace(name='fixture', tracers=[], closed=False)\n"
        "    Path(__file__).with_name('tools.py').write_text('VALUE = 2\\n')\n"
        "    return NEW_AGENT\n"
    )

    class ManagedRunner:
        def __init__(self, *, agent, **kwargs):
            self.agent = agent

        async def close(self):
            self.agent.closed = True

    monkeypatch.setattr(veadk, "Runner", ManagedRunner)
    _, factory = load_integration(path)
    adapter = factory()
    adapter.capture_trajectory = False
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        await adapter.build(SimpleNamespace(workspace=tmp_path / "runtime", assets=[]))
    module = json.loads(path.read_text())["factory"].split(":")[0]
    assert sys.modules[module].NEW_AGENT.closed, (
        "failed code validation leaked the created Agent instance"
    )


def test_generated_editable_factory_is_included_in_code_identity(tmp_path):
    _, _, path = recovery_project(tmp_path)
    spec = json.loads(path.read_text())
    spec.update(schemaVersion=2, factoryFile="rsi_factory.py")
    path.write_text(json.dumps(spec))
    _, factory = load_integration(path)
    adapter = factory()
    metadata = adapter.metadata_factory(None, None).to_dict()
    assert metadata["agentCodeDigest"] and metadata["adapter"]["codeDigest"]
    wrapper = path.with_name("rsi_factory.py")
    wrapper.write_text(wrapper.read_text() + "\n# changed editable factory\n")
    with pytest.raises(ConfigurationError, match="RecoveryCodeChanged"):
        adapter.metadata_factory(None, None)


def test_changed_editable_factory_changes_new_host_identity(tmp_path):
    project, package, path = recovery_project(tmp_path)
    wrapper = path.with_name("rsi_factory.py")
    entrypoint = f"{package.name}.agent:create_agent"
    first = RecoveryIdentity(project, [package.name], entrypoint, wrapper_path=wrapper)
    wrapper.write_text(wrapper.read_text() + "\n# changed editable factory\n")
    second = RecoveryIdentity(project, [package.name], entrypoint, wrapper_path=wrapper)
    assert second.agent_digest != first.agent_digest
    assert second.adapter_digest == first.adapter_digest
