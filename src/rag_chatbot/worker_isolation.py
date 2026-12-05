"""Optional kernel-enforced Linux network restriction for an inference worker."""

import ctypes
import errno
import sys


class IsolationUnavailable(RuntimeError):
    """The requested network policy could not be installed."""


def deny_worker_network():
    """Install a non-privileged filter before model libraries initialize.

    Existing multiprocessing pipes and local socket pairs remain usable.
    This policy does not restrict filesystem reads.
    """
    if sys.platform != "linux":
        raise IsolationUnavailable("This worker policy requires Linux and libseccomp")
    try:
        library = ctypes.CDLL("libseccomp.so.2")
    except OSError as error:
        raise IsolationUnavailable("The Linux worker network filter is unavailable") from error

    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    library.seccomp_release.restype = None
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_load.restype = ctypes.c_int
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    library.seccomp_rule_add.restype = ctypes.c_int

    allow, deny = 0x7FFF0000, 0x00050000 | errno.EPERM
    context = library.seccomp_init(allow)
    if not context:
        raise IsolationUnavailable("The worker network filter could not be initialized")
    try:
        for name in (b"socket", b"socketcall", b"connect", b"bind", b"listen", b"accept", b"accept4",
                     b"sendto", b"sendmsg", b"sendmmsg", b"recvmmsg", b"io_uring_setup", b"io_uring_enter"):
            syscall = library.seccomp_syscall_resolve_name(name)
            if syscall != -1 and library.seccomp_rule_add(context, deny, syscall, 0) != 0:
                raise IsolationUnavailable("The worker network rule could not be installed")
            if syscall == -1 and name in {b"socket", b"connect"}:
                raise IsolationUnavailable("The worker network policy does not support this architecture")
        if library.seccomp_load(context) != 0:
            raise IsolationUnavailable("The kernel rejected the worker network filter")
    finally:
        library.seccomp_release(context)
