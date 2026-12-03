"""AI-edited image localization experiments."""
import hashlib
import os

os.environ.setdefault("XFORMERS_DISABLED", "1")

if not hasattr(hashlib, "file_digest"):
    def _file_digest(fileobj, digest):
        h = hashlib.new(digest) if isinstance(digest, str) else digest()
        while chunk := fileobj.read(1 << 20):
            h.update(chunk)
        return h

    hashlib.file_digest = _file_digest  # type: ignore[attr-defined]

