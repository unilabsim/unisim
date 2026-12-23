"""Independent optional backend built on :mod:`mujoco_warp`.

This package deliberately owns its own runtime implementation.  It may reuse
shared *cold-path* scene materialization helpers, but it never subclasses or
reads runtime-private state from another adapter.
"""

from __future__ import annotations


def __getattr__(name: str):
    if name in ("MjwarpBackend", "MjwarpNativeHandles"):
        from . import backend

        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MjwarpBackend",
    "MjwarpNativeHandles",
]
