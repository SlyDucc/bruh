"""Identify each native build when JAX registers its handlers."""

import ctypes
import hashlib
from functools import cache


@cache
def registered_digest(path: str) -> str | None:
    """Read once at registration. A later install can replace the file under the same name."""
    try:
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        # An already loaded library can outlive the file on disk.
        return None


def library_identity(library) -> dict:
    """Keep a fingerprint even for older libraries that predate the Sim revision export."""
    source = getattr(library, "sim_source_id", None)
    if source is not None:
        source.restype = ctypes.c_char_p
        source = source()
    return {"sha256": registered_digest(library._name), "sim_revision": source.decode("ascii") if source else None}
