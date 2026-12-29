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

"""Content identities for discovered or explicitly selected integration code."""

import hashlib
import importlib.abc
import importlib.machinery
import os
import re
import site
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path

import veadk

from ._io import checked_file, json_bytes, safe_path
from .errors import ConfigurationError, WorkspaceError

MAX_CODE_FILES = 4096
MAX_CODE_BYTES = 64 * 1024**2
MAX_CODE_FILE_BYTES = 8 * 1024**2
PRIVATE_NAMES = {
    ".rsi",
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "credentials.json",
    "env.sh",
}
PROJECT_FILES = {
    "pyproject.toml",
    "uv.lock",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "setup.cfg",
}


def discover_code_paths(project, *, workspace_path=None, wrapper_path=None):
    """Select Python sources and dependency manifests, excluding known runtime trees."""
    project = Path(project).resolve(strict=True)
    workspace = Path(workspace_path).resolve() if workspace_path is not None else None
    wrapper = Path(wrapper_path).absolute() if wrapper_path is not None else None
    result = []
    directories = 0

    def walk_error(error):
        raise error

    try:
        for directory, dirs, files in os.walk(
            project, followlinks=False, onerror=walk_error
        ):
            directories += 1
            if directories > MAX_CODE_FILES:
                raise ConfigurationError("RecoveryCodeDirectoryLimit")
            root = Path(directory)
            dirs[:] = sorted(
                name
                for name in dirs
                if not name.startswith(".")
                and name
                not in PRIVATE_NAMES
                | {"__pycache__", "__pypackages__", "build", "dist"}
                and not (root / name).is_symlink()
                and not (root / name / "pyvenv.cfg").is_file()
                # The Agent project itself may also be its persistent workspace.
                and (
                    workspace == project
                    or workspace is None
                    or root / name != workspace
                )
            )
            for name in sorted(files):
                path = root / name
                if name.startswith(".") or path == wrapper:
                    continue
                if (
                    path.suffix == ".py"
                    or name in PROJECT_FILES
                    or (name.startswith("requirements") and path.suffix == ".txt")
                ):
                    result.append(path.relative_to(project).as_posix())
                    if len(result) > MAX_CODE_FILES:
                        raise ConfigurationError("RecoveryCodeFileLimit")
    except OSError as exc:
        raise ConfigurationError("RecoveryCodeScopeInvalid") from exc
    return result


def code_files(root, paths):
    """Read a bounded relative whitelist without following links or retaining source bodies."""
    if not isinstance(paths, (list, tuple)) or not paths or len(paths) > MAX_CODE_FILES:
        raise ConfigurationError("InvalidRecoveryCodePaths")
    root = Path(root).resolve(strict=True)
    files = {}
    total = 0

    def visit(path):
        nonlocal total
        relative = path.relative_to(root)
        current = root
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ConfigurationError("RecoveryCodeSymbolicLink")
        if path.name == "__pycache__" or path.suffix in {".pyc", ".pyo"}:
            return
        if any(
            part in PRIVATE_NAMES or part.startswith(".") for part in relative.parts
        ):
            raise ConfigurationError("RecoveryCodePrivateOrRuntimePath")
        if path.is_dir():
            for child in sorted(path.iterdir()):
                visit(child)
        elif path.is_file():
            key = relative.as_posix()
            if key not in files:
                if len(files) >= MAX_CODE_FILES:
                    raise ConfigurationError("RecoveryCodeFileLimit")
                data = checked_file(path, limit=MAX_CODE_FILE_BYTES, root=root)
                total += len(data)
                if total > MAX_CODE_BYTES:
                    raise ConfigurationError("RecoveryCodeByteLimit")
                files[key] = hashlib.sha256(data).hexdigest()
        else:
            raise ConfigurationError("RecoveryCodeFileUnavailable")

    try:
        for value in paths:
            visit(root / safe_path(value))
    except (OSError, ValueError, WorkspaceError) as exc:
        raise ConfigurationError("RecoveryCodeScopeInvalid") from exc
    if not files:
        raise ConfigurationError("RecoveryCodeScopeEmpty")
    return dict(sorted(files.items()))


def environment_versions():
    """Strict environment identity, independent of installation directory or discovery order."""
    values = {}
    for package in distributions():
        name, version = package.metadata.get("Name"), package.version
        if not name or not version:
            raise ConfigurationError("RecoveryDependencyIdentityUnavailable")
        name = re.sub(r"[-_.]+", "-", name).lower()
        if name in values and values[name] != version:
            raise ConfigurationError("RecoveryDependencyIdentityAmbiguous")
        values[name] = version
    if len(values) > MAX_CODE_FILES:
        raise ConfigurationError("RecoveryDependencyLimit")
    return [{"name": name, "version": value} for name, value in sorted(values.items())]


def content_identity(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


class _DeclaredSourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, identity, name, path, expected):
        super().__init__(name, str(path))
        self.identity, self.source_path, self.expected = identity, path, expected

    def get_code(self, fullname):
        data = checked_file(
            self.source_path, limit=MAX_CODE_FILE_BYTES, root=self.identity.project
        )
        if hashlib.sha256(data).hexdigest() != self.expected:
            raise ConfigurationError("RecoveryCodeChanged")
        # Compile verified bytes, never a stale same-size/mtime .pyc.
        return compile(data, str(self.source_path), "exec", dont_inherit=True)


class _DeclaredImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, identity):
        self.identity = identity

    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not spec.origin or not spec.has_location:
            return None
        source = Path(spec.origin).resolve()
        if (
            fullname.startswith("veadk.")
            and source.is_relative_to(self.identity.framework_root)
            and source.relative_to(self.identity.framework_root).as_posix()
            in self.identity.framework_files
        ):
            return None
        if source.is_relative_to(self.identity.sdk_root) or any(
            source.is_relative_to(root) for root in self.identity.environment_roots
        ):
            return None
        if not source.is_relative_to(self.identity.project):
            if any(
                source.is_relative_to(root) for root in self.identity.stdlib_roots
            ) and not {
                "site-packages",
                "dist-packages",
            }.intersection(source.parts):
                return None
            raise ConfigurationError("RecoveryImportOutsideCodeScope")
        key = source.relative_to(self.identity.project).as_posix()
        if key not in self.identity.files or source.suffix != ".py":
            raise ConfigurationError("RecoveryImportOutsideCodeScope")
        spec.loader = _DeclaredSourceLoader(
            self.identity, fullname, source, self.identity.files[key]
        )
        return spec


class RecoveryIdentity:
    """One spawned host's loaded code conditions; changed files require a new host and Run check."""

    def __init__(
        self, project, paths, entrypoint, *, wrapper_path=None, workspace_path=None
    ):
        self.project = Path(project).resolve(strict=True)
        self.paths = tuple(paths) if paths is not None else None
        self.entrypoint = entrypoint
        self.workspace_path = workspace_path
        self.wrapper_path = Path(wrapper_path) if wrapper_path is not None else None
        self.files = code_files(self.project, self._code_paths())
        self.wrapper_digest = (
            hashlib.sha256(self._wrapper_bytes()).hexdigest()
            if self.wrapper_path
            else None
        )
        module = entrypoint.split(":", 1)[0].replace(".", "/")
        candidates = [
            self.project / prefix / suffix
            for prefix in ("src", "")
            for suffix in (module + ".py", module + "/__init__.py")
        ]
        self.factory_path = next((path for path in candidates if path.is_file()), None)
        if (
            self.factory_path is None
            or self.factory_path.relative_to(self.project).as_posix() not in self.files
        ):
            raise ConfigurationError("RecoveryFactoryOutsideCodeScope")
        self.sdk_root = Path(__file__).resolve().parent
        roots = list(site.getsitepackages())
        if site.ENABLE_USER_SITE:
            roots.append(site.getusersitepackages())
        self.environment_roots = tuple(Path(path).resolve() for path in roots)
        self.stdlib_roots = tuple(
            Path(sysconfig.get_path(name)).resolve()
            for name in ("stdlib", "platstdlib")
        )
        self.sdk_files = code_files(
            self.sdk_root, [path.name for path in sorted(self.sdk_root.iterdir())]
        )
        # Editable VeADK installations resolve outside site-packages. Bind their
        # framework code to the Adapter digest instead of trusting the checkout.
        self.framework_root = Path(veadk.__file__).resolve().parent
        self.framework_files = self._framework_files()
        self.dependencies = environment_versions()
        self.agent_digest = content_identity(
            {
                "format": "agent-code-v1",
                "entrypoint": entrypoint,
                "files": self.files,
                "dependencies": self.dependencies,
                **(
                    {"editableFactory": self.wrapper_digest}
                    if self.wrapper_path
                    else {}
                ),
            }
        )
        self.adapter_digest = content_identity(
            {
                "format": "veadk-evolve-adapter-code-v1",
                "files": self.sdk_files,
                "frameworkFiles": self.framework_files,
            }
        )

    def _framework_files(self):
        paths = [
            path
            for path in discover_code_paths(self.framework_root)
            if path.endswith(".py") and not path.startswith("evolve/")
        ]
        return code_files(self.framework_root, paths)

    def _code_paths(self):
        if self.paths is not None:
            return self.paths
        return discover_code_paths(
            self.project,
            workspace_path=self.workspace_path,
            wrapper_path=self.wrapper_path,
        )

    def _wrapper_bytes(self):
        return checked_file(
            self.wrapper_path, limit=64 * 1024, root=self.wrapper_path.parent
        )

    def load_wrapper_factory(self, name):
        """Execute exactly the editable factory bytes recorded in this host's identity."""
        data = self._wrapper_bytes()
        if hashlib.sha256(data).hexdigest() != self.wrapper_digest:
            raise ConfigurationError("RecoveryCodeChanged")
        namespace = {
            "__file__": str(self.wrapper_path),
            "__name__": "<run_path>",
            "__package__": "",
            "__spec__": None,
        }
        exec(
            compile(data, str(self.wrapper_path), "exec", dont_inherit=True), namespace
        )
        return namespace.get(name)

    def install_import_guard(self):
        sys.meta_path.insert(0, _DeclaredImportFinder(self))

    def verify(self, workspace=None):
        paths = self._code_paths()
        if workspace is not None:
            workspace = Path(workspace).resolve()
            for selected in paths:
                path = self.project / selected
                if (
                    path == workspace
                    or path in workspace.parents
                    or workspace in path.parents
                ):
                    raise ConfigurationError("RecoveryCodeOverlapsRuntimeWorkspace")
        if (
            code_files(self.project, paths) != self.files
            or (
                self.wrapper_path is not None
                and hashlib.sha256(self._wrapper_bytes()).hexdigest()
                != self.wrapper_digest
            )
            or code_files(
                self.sdk_root, [path.name for path in sorted(self.sdk_root.iterdir())]
            )
            != self.sdk_files
            or self._framework_files() != self.framework_files
            or environment_versions() != self.dependencies
        ):
            raise ConfigurationError("RecoveryCodeChanged")
