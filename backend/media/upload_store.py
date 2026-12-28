"""Safe server-UUID upload storage isolated from public web roots."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_EXTENSIONS = ALLOWED_VIDEO_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS
_HEX_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_CHUNK_SIZE = 65536


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails extension, size, or emptiness validation."""


@dataclass(frozen=True)
class StoredUpload:
    upload_id: str
    original_filename: str
    stored_path: Path
    size_bytes: int
    sha256: str
    extension: str
    content_type: Optional[str] = None


class UploadStore:
    """Stores uploads under server-generated UUID names with SHA-256 checksums."""

    def __init__(self, storage_dir: str | Path) -> None:
        self.root = Path(storage_dir).resolve()
        self.uploads_dir = (self.root / "uploads").resolve()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(
        self,
        filename: str,
        stream: BinaryIO,
        max_bytes: int,
        content_type: Optional[str] = None,
    ) -> StoredUpload:
        safe_original_name = Path(filename or "").name
        ext = Path(safe_original_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise UploadValidationError(f"Unsupported file extension '{ext or '<none>'}'.")

        upload_id = uuid.uuid4().hex
        target = (self.uploads_dir / f"{upload_id}{ext}").resolve()
        if target.parent != self.uploads_dir:
            raise UploadValidationError("Resolved upload path escaped storage directory.")

        hasher = hashlib.sha256()
        total = 0
        try:
            with target.open("wb") as out:
                while True:
                    chunk = stream.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise UploadValidationError(
                            f"Upload exceeds maximum allowed size of {max_bytes} bytes."
                        )
                    hasher.update(chunk)
                    out.write(chunk)
            if total == 0:
                raise UploadValidationError("Uploaded file is empty.")
        except Exception:
            if target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass
            raise

        return StoredUpload(
            upload_id=upload_id,
            original_filename=safe_original_name,
            stored_path=target,
            size_bytes=total,
            sha256=hasher.hexdigest(),
            extension=ext,
            content_type=content_type,
        )

    def get_path(self, upload_id: str) -> Optional[Path]:
        if not _HEX_ID_RE.match(upload_id or ""):
            return None
        matches = list(self.uploads_dir.glob(f"{upload_id}.*"))
        for m in matches:
            resolved = m.resolve()
            if resolved.parent == self.uploads_dir and resolved.is_file():
                return resolved
        return None

    def delete(self, upload_id: str) -> None:
        path = self.get_path(upload_id)
        if path is not None and path.exists():
            try:
                path.unlink()
            except OSError:
                pass
