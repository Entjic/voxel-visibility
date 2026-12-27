"""Compiles a C kernel on first use and whenever its source is newer than the library."""
import ctypes
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TUNE = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"


def compiled(source, *flags):
    source = ROOT / source
    target = ROOT / "build" / f"{source.stem}.so"
    if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
        target.parent.mkdir(exist_ok=True)
        partial = target.with_suffix(f".{os.getpid()}")
        compiler = os.environ.get("CC", "/usr/bin/cc")
        subprocess.run([compiler, "-O3", TUNE, *flags, "-shared", "-fPIC", "-o", partial, source, "-lm"], check=True)
        os.replace(partial, target)
    return ctypes.CDLL(str(target))
