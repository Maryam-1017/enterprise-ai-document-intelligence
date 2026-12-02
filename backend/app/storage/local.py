"""Object storage.

Local filesystem today, behind an interface shaped like S3 so swapping in boto3
is a new class rather than a rewrite. Keys are content-addressed and namespaced
by organization:

    <org_id>/<sha256>.<ext>

Content addressing gives deduplication for free and means a malicious filename
never reaches the filesystem - the stored name is a hash, and the original is
kept only as a database column.
"""

from __future__ import annotations

import hashlib
import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from app.config import get_settings

settings = get_settings()

READ_CHUNK = 1024 * 1024


class StorageError(Exception):
    pass


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(READ_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


class Storage(ABC):
    @abstractmethod
    def save(self, *, organization_id: str, content_hash: str, extension: str, data: bytes) -> str: ...

    @abstractmethod
    def path_for(self, key: str) -> Path: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...


class LocalStorage(Storage):
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or settings.storage_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        candidate = (self.root / key).resolve()
        root = self.root.resolve()
        # Defence in depth: keys are generated internally, but a path that
        # escapes the storage root is never served regardless of how it arose.
        if root not in candidate.parents and candidate != root:
            raise StorageError(f"Storage key escapes the storage root: {key!r}")
        return candidate

    def build_key(self, *, organization_id: str, content_hash: str, extension: str) -> str:
        ext = extension if extension.startswith(".") else f".{extension}" if extension else ""
        return f"{organization_id}/{content_hash}{ext}"

    def save(self, *, organization_id: str, content_hash: str, extension: str, data: bytes) -> str:
        key = self.build_key(
            organization_id=organization_id, content_hash=content_hash, extension=extension
        )
        destination = self._resolve(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            # Write-then-rename so a crash mid-write cannot leave a truncated
            # file sitting at a key the database already considers valid.
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(destination)
        return key

    def path_for(self, key: str) -> Path:
        path = self._resolve(key)
        if not path.exists():
            raise StorageError(f"Stored file is missing: {key}")
        return path

    def delete(self, key: str) -> None:
        try:
            self._resolve(key).unlink(missing_ok=True)
        except StorageError:
            raise
        except OSError:
            pass

    def exists(self, key: str) -> bool:
        try:
            return self._resolve(key).exists()
        except StorageError:
            return False

    def usage_bytes(self, organization_id: str | None = None) -> int:
        base = self.root / organization_id if organization_id else self.root
        if not base.exists():
            return 0
        return sum(f.stat().st_size for f in base.rglob("*") if f.is_file())

    def clear(self) -> None:
        """Remove everything. Test helper - never called by application code."""
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)


_storage: Storage | None = None


def get_storage() -> Storage:
    global _storage
    if _storage is None:
        _storage = LocalStorage()
    return _storage


def reset_storage() -> None:
    global _storage
    _storage = None
