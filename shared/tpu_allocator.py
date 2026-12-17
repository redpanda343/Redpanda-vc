"""Host allocator setup for Linux TPU workers, before starting Python."""

import ctypes.util
import sys


def preload_tcmalloc(env):
    """Update a child environment without replacing an existing allocator."""
    if not sys.platform.startswith("linux") or env.get("RVC_TPU_TCMALLOC") == "0":
        return
    current = env.get("LD_PRELOAD", "")
    if any(name in current for name in ("tcmalloc", "jemalloc", "mimalloc", "tbbmalloc")):
        return
    library = ctypes.util.find_library("tcmalloc_minimal") or ctypes.util.find_library("tcmalloc")
    if library:
        env["LD_PRELOAD"] = f"{library}:{current}" if current else library
