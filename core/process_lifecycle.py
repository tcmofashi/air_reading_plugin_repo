from __future__ import annotations

import ctypes
import os
import signal
from collections.abc import Callable


_PR_SET_PDEATHSIG = 1


def build_parent_death_preexec(sig: int = signal.SIGTERM) -> Callable[[], None]:
    """Return a preexec hook that terminates the child if its parent dies.

    This is Linux-only best-effort behavior built on prctl(PR_SET_PDEATHSIG).
    If the platform call is unavailable, the child simply starts without the
    parent-death guard.
    """

    parent_pid = os.getpid()
    signal_number = int(sig)

    def _preexec() -> None:
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
            libc.prctl.restype = ctypes.c_int
            if libc.prctl(_PR_SET_PDEATHSIG, signal_number, 0, 0, 0) != 0:
                return
            if os.getppid() != parent_pid:
                os.kill(os.getpid(), signal_number)
        except Exception:
            return

    return _preexec
