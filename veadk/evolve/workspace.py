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

"""Source workspace ownership and immutable file descriptions."""

import os
from dataclasses import replace
from pathlib import Path

from ._io import atomic_write, json_bytes, nonempty, strict_json
from .errors import WorkspaceError

MODULES = ("skills", "prompts", "tools", "memory")


class Workspace:
    def __init__(self, path, *, workspace_id, agent_id):
        self.root = Path(path).absolute()
        self.identity = {
            "workspaceId": nonempty(workspace_id, "workspace_id"),
            "agentId": nonempty(agent_id, "agent_id"),
        }
        self._lock = None

    def open(self, *, initialize=True):
        import fcntl

        if self._lock is not None:
            return self
        if self.root.is_symlink():
            raise WorkspaceError("SymbolicLinkRejected")
        self.root.mkdir(parents=True, exist_ok=True)
        self.root = self.root.resolve()
        internal = self.root / ".rsi"
        if internal.is_symlink():
            raise WorkspaceError("SymbolicLinkRejected")
        internal.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(
            internal / "owner.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            identity = internal / "identity.json"
            if identity.exists():
                if (
                    identity.is_symlink()
                    or strict_json(identity.read_bytes()) != self.identity
                ):
                    raise WorkspaceError("WorkspaceIdentityMismatch")
            else:
                atomic_write(identity, json_bytes(self.identity), overwrite=False)
        except BaseException:
            os.close(fd)
            raise
        self._lock = fd
        if initialize:
            try:
                self.initialize()
            except BaseException:
                self.close()
                raise
        return self

    def close(self):
        if self._lock is not None:
            import fcntl

            fcntl.flock(self._lock, fcntl.LOCK_UN)
            os.close(self._lock)
            self._lock = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *_):
        self.close()

    def initialize(self, confirmed_assets=()):
        if self._lock is None:
            raise WorkspaceError("WorkspaceNotOwned")
        for name in MODULES:
            directory = self.root / name
            if directory.is_symlink() or (
                directory.exists() and not directory.is_dir()
            ):
                raise WorkspaceError("ModuleDirectoryConflict")
            directory.mkdir(exist_ok=True)
        return self.reconcile_manifest(confirmed_assets)

    def reconcile_manifest(self, confirmed_assets=()):
        import uuid

        import yaml

        from ._io import checked_file
        from .models import AssetDescriptor

        if self._lock is None:
            raise WorkspaceError("WorkspaceNotOwned")
        manifest = self.root / "manifest.yaml"
        old_bytes = (
            checked_file(manifest, limit=8 * 1024**2, root=self.root)
            if manifest.exists()
            else None
        )
        old = parse_manifest(old_bytes) if old_bytes is not None else []
        # A local move can precede the remote acknowledgement; keep only the latest
        # manifest path for each identity rather than counting it as two assets.
        previous_ids = {item.asset_id: item for item in confirmed_assets}
        previous_ids.update({item.asset_id: item for item in old})
        previous = {item.relative_path: item for item in previous_ids.values()}
        discovered = []
        for current, directories, files in os.walk(
            self.root / "skills", followlinks=False
        ):
            directories.sort()
            for name in directories + files:
                path = Path(current) / name
                if path.is_symlink():
                    raise WorkspaceError("SymbolicLinkRejected")
            if "SKILL.md" in files:
                relative = Path(current).relative_to(self.root).as_posix()
                if relative == "skills":
                    raise WorkspaceError("SkillMustHavePackageDirectory")
                discovered.append(relative)
                directories[:] = []
        missing = [asset for path, asset in previous.items() if path not in discovered]
        unknown = [path for path in discovered if path not in previous]
        relocated = {}
        if missing and unknown:
            cache = self._asset_identities()
            signatures = {path: self._live_asset_digest(path) for path in unknown}
            for path, signature in signatures.items():
                matches = [
                    asset for asset in missing if cache.get(asset.asset_id) == signature
                ]
                if len(matches) != 1 or list(signatures.values()).count(signature) != 1:
                    # A path move plus edits, or identical packages, cannot prove identity.
                    # Keep the previous manifest until the user explicitly maps the IDs.
                    raise WorkspaceError("AssetRelocationNeedsManifestUpdate")
                relocated[path] = replace(matches[0], relative_path=path)
        found = [
            previous.get(path)
            or relocated.get(path)
            or AssetDescriptor(
                "asset_" + uuid.uuid4().hex, Path(path).name, "SKILL", path, True
            )
            for path in discovered
        ]
        found = [
            replace(
                item,
                asset_version=self._live_asset_digest(item.relative_path, version=True),
            )
            if item.asset_version is None or item.asset_version.startswith("sha256:")
            else item
            for item in found
        ]
        found.sort(key=lambda item: item.relative_path)
        value = {"schemaVersion": 1, "assets": [item.to_dict() for item in found]}
        if old_bytes is None or parse_manifest_value(old_bytes) != value:
            if manifest.exists():
                current_bytes = checked_file(
                    manifest, limit=8 * 1024**2, root=self.root
                )
                if current_bytes != old_bytes:
                    raise WorkspaceError("ManifestChangedDuringScan")
            raw = yaml.safe_dump(value, allow_unicode=True, sort_keys=False).encode()
            atomic_write(manifest, raw, overwrite=old_bytes is not None)
        return tuple(found)

    def _asset_identities(self):
        from ._io import checked_file, sha256_string

        path = self.root / ".rsi/asset-identities.json"
        if not path.exists():
            return {}
        value = strict_json(checked_file(path, limit=8 * 1024**2, root=self.root))
        if (
            not isinstance(value, dict)
            or set(value) != {"schemaVersion", "assets"}
            or type(value["schemaVersion"]) is not int
            or value["schemaVersion"] != 1
            or not isinstance(value["assets"], dict)
        ):
            raise WorkspaceError("InvalidAssetIdentityCache")
        for signature in value["assets"].values():
            sha256_string(signature)
        return value["assets"]

    def _live_asset_digest(self, relative, *, version=False):
        from ._io import checked_file, digest

        entries, files = [], {}
        for directory, dirs, names in os.walk(self.root / relative, followlinks=False):
            dirs.sort()
            for name in dirs + names:
                if (Path(directory) / name).is_symlink():
                    raise WorkspaceError("SymbolicLinkRejected")
            entries.append(
                {
                    "path": Path(directory).relative_to(self.root).as_posix(),
                    "kind": "DIRECTORY",
                }
            )
            for name in sorted(names):
                path = Path(directory) / name
                key = path.relative_to(self.root).as_posix()
                entries.append({"path": key, "kind": "FILE"})
                files[key] = {
                    "sha256": digest(
                        checked_file(path, limit=32 * 1024**2, root=self.root)
                    )
                }
        if version:
            return automatic_asset_version(entries, files, relative)
        return asset_identity_digest(entries, files, relative)

    def scan(self, confirmed_assets=()):
        import stat

        from ._io import checked_file, digest, safe_path

        assets = self.initialize(confirmed_assets)
        entries, files, total = [], {}, 0
        internal = self.root / ".rsi/sync-pending/files"
        internal.mkdir(parents=True, exist_ok=True, mode=0o700)
        paths = [self.root / "manifest.yaml"]
        for module in MODULES:
            for directory, dirs, names in os.walk(
                self.root / module, followlinks=False
            ):
                dirs.sort()
                paths.append(Path(directory))
                for name in dirs:
                    if (Path(directory) / name).is_symlink():
                        raise WorkspaceError("SymbolicLinkRejected")
                paths.extend(Path(directory) / name for name in sorted(names))
        if len(paths) > 10000:
            raise WorkspaceError("WorkspaceEntryLimit")
        for path in sorted(paths):
            relative = safe_path(path.relative_to(self.root).as_posix())
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                entries.append({"path": relative, "kind": "DIRECTORY"})
                continue
            data = checked_file(path, limit=32 * 1024**2, root=self.root)
            total += len(data)
            if total > 256 * 1024**2:
                raise WorkspaceError("WorkspaceByteLimit")
            sha = digest(data)
            spool = internal / sha
            if not spool.exists():
                atomic_write(spool, data, overwrite=False)
            elif digest(checked_file(spool, limit=32 * 1024**2, root=internal)) != sha:
                raise WorkspaceError("SpoolDigestMismatch")
            files[relative] = {"sha256": sha, "size": len(data), "spool": str(spool)}
            entries.append({"path": relative, "kind": "FILE"})
        raw_manifest = checked_file(
            Path(files["manifest.yaml"]["spool"]), limit=8 * 1024**2
        )
        if parse_manifest(raw_manifest) != list(assets):
            raise WorkspaceError("ManifestChangedDuringScan")
        if (
            checked_file(self.root / "manifest.yaml", limit=8 * 1024**2, root=self.root)
            != raw_manifest
        ):
            raise WorkspaceError("ManifestChangedDuringScan")
        for asset in assets:
            if asset.asset_version.startswith(
                "sha256:"
            ) and asset.asset_version != automatic_asset_version(
                entries, files, asset.relative_path
            ):
                raise WorkspaceError("AssetChangedDuringScan")
        identity = {
            "entries": entries,
            "files": {
                key: {"sha256": item["sha256"], "size": item["size"]}
                for key, item in files.items()
            },
            "assets": [item.to_dict() for item in assets],
        }
        # Only confirmed local scan bytes establish a rename identity; never upload this cache.
        cache = {
            "schemaVersion": 1,
            "assets": {
                asset.asset_id: asset_identity_digest(
                    entries, files, asset.relative_path
                )
                for asset in assets
            },
        }
        atomic_write(self.root / ".rsi/asset-identities.json", json_bytes(cache))
        return {
            "entries": entries,
            "files": files,
            "assets": identity["assets"],
            "digest": digest(json_bytes(identity)),
        }


def automatic_asset_version(entries, files, relative):
    """Hash only immutable asset-relative paths, kinds and full file hashes; no label or storage route."""
    import hashlib
    import json

    records = [
        [
            entry["path"][len(relative) :].lstrip("/"),
            entry["kind"],
            files[entry["path"]]["sha256"] if entry["kind"] == "FILE" else "",
        ]
        for entry in sorted(entries, key=lambda item: item["path"].encode("utf-8"))
        if entry["path"] == relative or entry["path"].startswith(relative + "/")
    ]
    raw = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:12]


def asset_identity_digest(entries, files, relative):
    from ._io import digest

    tree = [
        [
            entry["path"][len(relative) :].lstrip("/"),
            entry["kind"],
            files.get(entry["path"], {}).get("sha256"),
        ]
        for entry in sorted(entries, key=lambda item: item["path"])
        if entry["path"] == relative or entry["path"].startswith(relative + "/")
    ]
    return digest(json_bytes(tree))


def parse_manifest_value(data):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        out = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in out:
                raise WorkspaceError("ManifestDuplicateOrInvalidKey")
            out[key] = loader.construct_object(value_node, deep=deep)
        return out

    Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        value = yaml.load(data, Loader=Loader)
    except yaml.YAMLError as exc:
        raise WorkspaceError("InvalidManifestYAML") from exc
    if not isinstance(value, dict) or set(value) != {"schemaVersion", "assets"}:
        raise WorkspaceError("InvalidManifest")
    if (
        type(value["schemaVersion"]) is not int
        or value["schemaVersion"] != 1
        or not isinstance(value["assets"], list)
    ):
        raise WorkspaceError("InvalidManifestVersionOrAssets")
    return value


def parse_manifest(data):
    from .models import AssetDescriptor

    value = parse_manifest_value(data)
    assets = [AssetDescriptor.from_dict(item) for item in value["assets"]]
    ids, roots = set(), set()
    for asset in assets:
        if asset.asset_id in ids or any(
            asset.relative_path == root
            or asset.relative_path.startswith(root + "/")
            or root.startswith(asset.relative_path + "/")
            for root in roots
        ):
            raise WorkspaceError("AssetIdentityOrPathConflict")
        ids.add(asset.asset_id)
        roots.add(asset.relative_path)
    return assets
