"""Two things Windows knows and Python's standard library does not tell.

NanoScope asks the operating system two questions that have a one-line answer on macOS and
Linux and none in the standard library on Windows.

* **Is this process still running?**  POSIX asks with ``os.kill(pid, 0)``. On Windows that
  is not a question. Signal ``0`` is ``CTRL_C_EVENT`` there, so CPython calls
  ``GenerateConsoleCtrlEvent`` and, when the console refuses, opens the process with
  ``PROCESS_ALL_ACCESS`` and calls ``TerminateProcess`` (``os_kill_impl`` in CPython
  3.11's ``Modules/posixmodule.c``). It never raises ``ProcessLookupError``, so every dead
  pid looked alive, and for a live pid it could END the process it was asked about.
  :func:`process_is_running` asks without touching it.

* **Has this file been changed, even if its size and modified time were put back?**  POSIX
  answers with ``st_ctime``. On Windows ``st_ctime`` is the time the file was CREATED and
  does not move when the file is rewritten. NTFS keeps the time of the last change of any
  kind as ``ChangeTime``, which ``os.stat`` does not return. :func:`file_change_time`
  reads it.

Both go through ``kernel32`` with :mod:`ctypes`, bound on first use. The module imports on
every platform, so its callers and their tests do too; the two functions work on Windows
only.
"""

from __future__ import annotations

import os

__all__ = ["process_is_running", "file_change_time"]

# -- winerror.h / winnt.h / winbase.h --------------------------------------------------------
_ERROR_INVALID_PARAMETER = 87           # OpenProcess: no process has this id
_SYNCHRONIZE = 0x00100000               # the right to wait on an object, and nothing else
_WAIT_OBJECT_0 = 0x00000000             # WaitForSingleObject: the process has exited
_FILE_READ_ATTRIBUTES = 0x0080
_FILE_SHARE_ANY = 0x00000007            # read | write | delete: stand in nobody's way
_OPEN_EXISTING = 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_BASIC_INFO_CLASS = 0              # FILE_INFO_BY_HANDLE_CLASS.FileBasicInfo
_MAX_PID = 0xFFFFFFFF                   # a process id is a DWORD

_bound = None


def _kernel32():
    """``(ctypes, kernel32, FILE_BASIC_INFO, INVALID_HANDLE_VALUE)``, bound once.

    Every prototype is declared: ctypes' default is a C ``int`` for arguments and results,
    which truncates a 64-bit ``HANDLE``. A private ``WinDLL`` rather than
    ``ctypes.windll.kernel32``, whose prototypes are shared with every library in the
    process and may have been set differently by one of them.
    """
    global _bound
    if _bound is None:
        import ctypes
        from ctypes import wintypes

        dll = ctypes.WinDLL("kernel32", use_last_error=True)
        dll.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        dll.OpenProcess.restype = wintypes.HANDLE
        dll.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        dll.WaitForSingleObject.restype = wintypes.DWORD
        dll.CloseHandle.argtypes = [wintypes.HANDLE]
        dll.CloseHandle.restype = wintypes.BOOL
        dll.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.HANDLE]
        dll.CreateFileW.restype = wintypes.HANDLE
        dll.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                     wintypes.LPVOID, wintypes.DWORD]
        dll.GetFileInformationByHandleEx.restype = wintypes.BOOL

        class FILE_BASIC_INFO(ctypes.Structure):
            _fields_ = [("CreationTime", ctypes.c_longlong),
                        ("LastAccessTime", ctypes.c_longlong),
                        ("LastWriteTime", ctypes.c_longlong),
                        ("ChangeTime", ctypes.c_longlong),
                        ("FileAttributes", wintypes.DWORD)]

        _bound = (ctypes, dll, FILE_BASIC_INFO, ctypes.c_void_p(-1).value)
    return _bound


def process_is_running(pid: int) -> bool:
    """Whether a process with this id is running on this machine. The process is not
    signalled, changed or ended by being asked.

    ``False`` only on evidence: Windows says no process has the id, or the process object
    is still there (something holds a handle to it) and it has exited. Anything else is
    ``True`` — a process this user may not open, an id no ``DWORD`` can hold, a failure
    that is not understood — because the caller deletes a file on ``False``.

    The process is opened with ``SYNCHRONIZE`` alone: enough to ask whether it has exited,
    and no use for anything else.
    """
    if not 0 < pid <= _MAX_PID:
        return True
    ctypes, kernel32, _info, _invalid = _kernel32()
    # ctypes keeps the last error per thread and hands the same value back until a call
    # sets a new one. Cleared first, so an ``OpenProcess`` that fails without saying why
    # cannot be read as the "no such process" an earlier probe left behind.
    ctypes.set_last_error(0)
    handle = kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
    if not handle:
        return ctypes.get_last_error() != _ERROR_INVALID_PARAMETER
    try:
        return kernel32.WaitForSingleObject(handle, 0) != _WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def file_change_time(path) -> int | None:
    """The file's ``ChangeTime``, in 100 ns steps since 1601, or ``None``.

    NTFS sets it to the system time whenever the file's contents or metadata change, and
    ``os.utime`` cannot set it: it sets the other times only, so a rewrite still shows
    here after the modified time has been put back. That system time is not the precise
    clock. In one run on a GitHub Windows machine (2026-12-02) 400 rewrites one after
    another gave 87 different values, the closest 0.3 ms apart, so two changes made closer
    together than the clock steps carry the same value.

    ``None`` means there is no such number to be had: the file cannot be opened even to
    read its attributes, or its volume keeps no change time and reports zero (Microsoft's
    FAT driver never fills the field in; exFAT has not been checked). A caller that needs
    to know the file is unchanged must then find out some other way.

    A symbolic link is followed, as ``os.stat`` follows it. The file is opened for its
    attributes only, which works while another program has it open or locked.
    """
    ctypes, kernel32, FILE_BASIC_INFO, invalid = _kernel32()
    handle = kernel32.CreateFileW(os.fspath(path), _FILE_READ_ATTRIBUTES, _FILE_SHARE_ANY,
                                  None, _OPEN_EXISTING, _FILE_FLAG_BACKUP_SEMANTICS, None)
    if handle is None or handle == invalid:
        return None
    try:
        info = FILE_BASIC_INFO()
        if not kernel32.GetFileInformationByHandleEx(
                handle, _FILE_BASIC_INFO_CLASS, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        return int(info.ChangeTime) if info.ChangeTime > 0 else None
    finally:
        kernel32.CloseHandle(handle)
