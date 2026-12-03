"""Three questions NanoScope has to put to Windows differently than to macOS.

Eight tests failed on the Windows runner and none on a Mac, in three places, and each was
the app asking Windows a POSIX question:

1. **Is that process still running?** ``atomic_write._pid_alive`` asked ``os.kill(pid, 0)``.
   On Windows signal 0 is ``CTRL_C_EVENT``: CPython 3.11 raises a console Ctrl+C and, when
   the console refuses, opens the process and TERMINATES it. It never said "no such
   process", so the orphan sweep removed nothing there, and it could end a NanoScope that
   was in the middle of a write.
2. **Remove this staging file.** ``atomic_write._discard`` unlinked the staging file of a
   write that had just failed. Windows does not delete a file that Python still has open,
   and a writer that fails may not have closed it (``np.savez_compressed`` has no
   ``finally``); the refusal was swallowed and the file stayed beside the user's.
3. **Has this file changed?** ``analysis_workspace.capture_model_reference`` keyed its
   fingerprint cache on ``st_ctime_ns``. On Windows that is the time the file was CREATED,
   so a model rewritten at the same size with its modified time put back looked unchanged.

HOW THIS FILE TESTS WINDOWS FROM A MAC. The first three parts run on every platform: they
drive the Windows branches and supply the operating system's answers themselves, and the
delete rule is imitated (a file this process has open is refused) where it is not real. The
last part runs on Windows only and puts the same questions to the real kernel, so that what
the first parts assume about Windows is checked where it is true.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from nanoscope.core import _win32, atomic_write
from nanoscope.core import analysis_workspace as workspace
from nanoscope.core.atomic_write import (
    staged_path,
    staged_write,
    staged_write_set,
    take_identity_notes,
    write_staged,
)

ON_WINDOWS = sys.platform == "win32"
windows_only = pytest.mark.skipif(
    not ON_WINDOWS, reason="puts the question to the real Windows kernel")


@pytest.fixture(autouse=True)
def _drained_ledger():
    """The identity ledger is process-global; no sentence may leak in or out of a test."""
    take_identity_notes()
    yield
    take_identity_notes()


def _waiting_child() -> subprocess.Popen:
    """A process that runs until its stdin is closed."""
    return subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                            stdin=subprocess.PIPE)


def _finish(child: subprocess.Popen) -> None:
    child.stdin.close()
    child.wait(timeout=60)


def _no_kill(*_args, **_kwargs):
    raise AssertionError("os.kill(pid, 0) is not a question on Windows: it can end the process")


# ================================================================================================
# 1 — is that process still running?
# ================================================================================================

def test_on_windows_liveness_comes_from_the_kernel_and_never_from_os_kill(monkeypatch):
    asked: list[int] = []
    monkeypatch.setattr(atomic_write, "_WINDOWS", True)
    monkeypatch.setattr(os, "kill", _no_kill)
    monkeypatch.setattr(_win32, "process_is_running",
                        lambda pid: asked.append(pid) or pid == 2222)
    assert atomic_write._pid_alive(1111) is False
    assert atomic_write._pid_alive(2222) is True
    assert asked == [1111, 2222]
    # Never asked at all, as on every platform: this process, and the ids that mean a group.
    assert atomic_write._pid_alive(os.getpid()) is True
    assert atomic_write._pid_alive(0) is True
    assert asked == [1111, 2222]


def test_on_windows_a_probe_that_cannot_answer_means_alive(monkeypatch):
    """A staging file is deleted on "not running", so not knowing must never read as that."""
    def broken(_pid):
        raise OSError("kernel32 would not say")

    monkeypatch.setattr(atomic_write, "_WINDOWS", True)
    monkeypatch.setattr(os, "kill", _no_kill)
    monkeypatch.setattr(_win32, "process_is_running", broken)
    assert atomic_write._pid_alive(1111) is True


def test_ids_that_are_no_windows_process_id_are_never_called_dead():
    """Decided before kernel32 is reached, so this holds (and runs) on every platform."""
    for pid in (0, -4, 2 ** 32, 2 ** 40):
        assert _win32.process_is_running(pid) is True


class _LastError:
    """ctypes' own per-thread copy of the last error: it keeps its value until a call sets
    another one."""

    def __init__(self, left_behind: int):
        self.value = left_behind

    def get_last_error(self) -> int:
        return self.value

    def set_last_error(self, value: int) -> int:
        previous, self.value = self.value, value
        return previous


def test_the_probe_reads_only_what_this_open_said(monkeypatch):
    """``process_is_running`` on every platform, with kernel32 played by the test. "No such
    process" must come from THIS ``OpenProcess`` and not from the error an earlier probe
    left behind, a wait that fails is not "it has exited", and a handle is always closed."""
    errors = _LastError(left_behind=87)            # an earlier probe met a dead pid
    closed: list[int] = []

    class Kernel32:
        answer: tuple = (None, None)               # (the handle, the error this open sets)
        wait = 0x102                               # WAIT_TIMEOUT: still running

        @staticmethod
        def OpenProcess(_access, _inherit, _pid):
            handle, error = Kernel32.answer
            if error is not None:
                errors.value = error
            return handle

        @staticmethod
        def WaitForSingleObject(_handle, _milliseconds):
            return Kernel32.wait

        @staticmethod
        def CloseHandle(handle):
            closed.append(handle)
            return 1

    monkeypatch.setattr(_win32, "_bound", (errors, Kernel32, None, None))

    Kernel32.answer = (None, None)                 # refused, and no reason given
    assert _win32.process_is_running(1234) is True
    Kernel32.answer = (None, 5)                    # ERROR_ACCESS_DENIED: there, not ours
    assert _win32.process_is_running(1234) is True
    Kernel32.answer = (None, 87)                   # ERROR_INVALID_PARAMETER: no such process
    assert _win32.process_is_running(1234) is False
    assert closed == []

    Kernel32.answer = (700, None)                  # opened, and still running
    assert _win32.process_is_running(1234) is True
    Kernel32.wait = 0                              # WAIT_OBJECT_0: opened, and it has exited
    assert _win32.process_is_running(1234) is False
    Kernel32.wait = 0xFFFFFFFF                     # WAIT_FAILED: not known, so not "exited"
    assert _win32.process_is_running(1234) is True
    assert closed == [700, 700, 700]


def test_on_windows_the_sweep_removes_a_dead_process_file_and_keeps_a_live_one(
        tmp_path, monkeypatch):
    monkeypatch.setattr(atomic_write, "_WINDOWS", True)
    monkeypatch.setattr(os, "kill", _no_kill)
    monkeypatch.setattr(_win32, "process_is_running", lambda pid: pid != 1111)
    debris = tmp_path / ".data.csv.saving-1111-abcdef12.csv"
    debris.write_bytes(b"partial")
    in_flight = tmp_path / ".other.csv.saving-2222-abcdef12.csv"
    in_flight.write_bytes(b"another NanoScope, mid-write")

    target = tmp_path / "data.csv"
    with staged_write(target) as fh:
        fh.write(b"fresh")

    assert not debris.exists()
    assert in_flight.exists()
    notes = take_identity_notes(target)
    assert len(notes) == 1 and "1 leftover staging file(s)" in notes[0], notes


def test_the_sweep_leaves_a_running_process_alone_and_clears_up_once_it_has_gone(tmp_path):
    """With real processes, on every platform. The first half is what ``os.kill(pid, 0)``
    could not promise on Windows: the other process is still running after being asked
    about. The second half holds its ``Popen`` on purpose — on Windows the exited process
    then still EXISTS as an object, the case "it is there, and it has exited"."""
    child = _waiting_child()
    try:
        in_flight = tmp_path / f".other.csv.saving-{child.pid}-abcdef12.csv"
        in_flight.write_bytes(b"another NanoScope, mid-write")
        target = tmp_path / "data.csv"
        with staged_write(target) as fh:
            fh.write(b"fresh")
        assert in_flight.exists(), "a running process's staging file is its own business"
        assert child.poll() is None, "being asked about must not end the process"
        assert take_identity_notes(target) == []
    finally:
        _finish(child)

    with staged_write(target) as fh:
        fh.write(b"again")
    assert not in_flight.exists(), "its process has gone: the file can never be finished"
    assert any("leftover staging file" in note for note in take_identity_notes(target))


# ================================================================================================
# 2 — remove this staging file (which its failed writer still has open)
# ================================================================================================

class _StillOpen(PermissionError):
    """What ``os.unlink`` raises on Windows for a file that something has open."""

    winerror = 32


def _open_in_this_process(path) -> bool:
    """Whether this process holds an open descriptor on ``path`` (macOS and Linux)."""
    try:
        wanted = os.stat(path)
    except OSError:
        return False
    for name in os.listdir("/dev/fd"):
        try:
            held = os.fstat(int(name))
        except (OSError, ValueError):
            continue
        if (held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino):
            return True
    return False


@pytest.fixture
def refusals(monkeypatch):
    """``os.unlink`` under Windows' rule — a file that is still open is not deleted — and
    the names it refused. Imitated on macOS and Linux; on Windows the rule is the real one
    and is only watched."""
    real_unlink = os.unlink
    refused: list[str] = []

    def unlink(path, *args, **kwargs):
        if not ON_WINDOWS and _open_in_this_process(path):
            refused.append(Path(path).name)
            raise _StillOpen(errno.EACCES, "The process cannot access the file because it "
                             "is being used by another process", os.fspath(path))
        try:
            return real_unlink(path, *args, **kwargs)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) in atomic_write._WINDOWS_STILL_OPEN:
                refused.append(Path(path).name)
            raise

    monkeypatch.setattr(os, "unlink", unlink)
    return refused


def _leaky_writer(staged):
    """Opens the staged path, writes half of it and fails. No ``with``, no ``finally``:
    the file is open for as long as anything keeps this frame."""
    handle = open(staged, "wb")
    handle.write(b"half a file")
    handle.flush()
    raise OSError(errno.ENOSPC, "No space left on device")


def _frames(exc: BaseException) -> dict:
    found = {}
    tb = exc.__traceback__
    while tb is not None:
        found[tb.tb_frame.f_code.co_name] = tb.tb_frame
        tb = tb.tb_next
    return found


@pytest.mark.parametrize("suffix,serializer", [(".npy", "save"), (".npz", "savez_compressed")])
def test_a_numpy_write_that_fails_part_way_leaves_only_the_file_it_was_replacing(
        tmp_path, monkeypatch, refusals, suffix, serializer):
    """The failure the Windows runner reported, under the rule that produced it.
    ``np.save`` closes its file on the way out; ``np.savez_compressed`` does not."""
    path = tmp_path / ("arrays" + suffix)
    getattr(np, serializer)(path, np.arange(8, dtype=np.float64))
    before = path.read_bytes()

    def partial_write(stream, *args, **kwargs):
        stream.write(b"incomplete NPY payload")
        raise OSError(28, "injected disk full after writing archive data")

    with monkeypatch.context() as patch:
        patch.setattr(np.lib.format, "write_array", partial_write)
        with pytest.raises(OSError):
            write_staged(path, getattr(np, serializer), np.arange(100))

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    assert len(refusals) == (1 if suffix == ".npz" else 0), (
        f"the archive is the one whose writer leaves it open: {refusals}")


def test_write_staged_removes_what_its_failed_writer_left_open(tmp_path, refusals):
    target = tmp_path / "table.csv"
    target.write_bytes(b"previous complete export")
    with pytest.raises(OSError):
        write_staged(target, _leaky_writer)
    assert target.read_bytes() == b"previous complete export"
    assert list(tmp_path.iterdir()) == [target]
    assert len(refusals) == 1, "refused while the writer's frame held it, removed after"


def test_a_staged_set_removes_what_a_failed_member_left_open(tmp_path, refusals):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    with pytest.raises(OSError):
        with staged_write_set() as group:
            group.stage(first).write_bytes(b"A")
            _leaky_writer(group.stage(second))
    assert list(tmp_path.iterdir()) == []
    assert len(refusals) == 1


def test_the_open_file_is_found_behind_a_failure_its_library_wrapped(tmp_path, refusals):
    """The frame holding the file belongs to the ORIGINAL exception, not to the one that
    reaches the staging code."""
    def wrapping_writer(staged):
        try:
            _leaky_writer(staged)
        except OSError as exc:
            raise RuntimeError("the export library gave up") from exc

    with pytest.raises(RuntimeError):
        write_staged(tmp_path / "table.csv", wrapping_writer)
    assert list(tmp_path.iterdir()) == []
    assert len(refusals) == 1


def test_a_file_its_caller_still_holds_stays_and_the_caller_is_not_disturbed(
        tmp_path, refusals):
    """A frame that is still running is nobody's to clear. Its file cannot be removed, so
    it is left — and nothing but the caller's own failure comes out."""
    target = tmp_path / "figure.pdf"
    with pytest.raises(RuntimeError, match="the caller's own failure"):
        with staged_path(target) as staged:
            held = open(staged, "wb")
            held.write(b"%PDF")
            raise RuntimeError("the caller's own failure")
    try:
        assert not held.closed
        held.write(b" and the caller can still use what it holds")
        assert [p.name for p in tmp_path.iterdir()] == [staged.name]
        assert refusals == [staged.name, staged.name], "asked twice, refused twice"
    finally:
        held.close()


def test_a_letting_go_that_itself_fails_leaves_the_writes_own_failure_standing(
        tmp_path, monkeypatch, refusals):
    """``_discard`` never raises: the rollback of a set runs it before the backups are put
    back. If the letting go fails, the staging file stays, and what comes out is still the
    write's own failure."""
    def no_room(_failure):
        raise MemoryError("no room to walk the traceback")

    monkeypatch.setattr(atomic_write, "_release_failed_writer", no_room)
    with pytest.raises(OSError, match="No space left on device") as failed:
        write_staged(tmp_path / "table.csv", _leaky_writer)
    handle = _frames(failed.value)["_leaky_writer"].f_locals["handle"]
    try:
        assert [".saving-" in p.name for p in tmp_path.iterdir()] == [True]
        assert len(refusals) == 1
    finally:
        handle.close()


def test_a_paused_generator_met_in_the_traceback_is_not_closed(tmp_path, refusals):
    """``frame.clear()`` closes a generator that is merely paused (CPython 3.11, 3.12), so
    generator frames are passed over."""
    kept: list[BaseException] = []

    def rows():
        try:
            raise ValueError("a bad row, kept for the report")
        except ValueError as exc:
            kept.append(exc)
        yield "first"
        yield "second"

    source = rows()
    assert next(source) == "first"          # paused; its frame is in kept[0]'s traceback

    def writer(staged):
        handle = open(staged, "wb")
        handle.write(b"half")
        handle.flush()
        raise kept[0]

    with pytest.raises(ValueError):
        write_staged(tmp_path / "rows.csv", writer)
    assert list(tmp_path.iterdir()) == []
    assert len(refusals) == 1
    assert next(source) == "second", "a generator that was only paused has been closed"


class _ReadOnly(PermissionError):
    """What ``os.unlink`` raises on Windows for a read-only file: refused, and not because
    anything has it open."""

    winerror = 5


@pytest.mark.parametrize("refusal", [None, PermissionError, _ReadOnly],
                         ids=["unlink-works", "not-permitted", "windows-access-denied"])
def test_without_that_refusal_a_failed_writers_frames_are_left_as_they_were(
        tmp_path, monkeypatch, refusal):
    """What macOS and Linux always get: the unlink works, or fails for a reason that is not
    "still open" — and then nothing about a failed write differs from before. Its
    traceback keeps every local a debugger would look for. The same goes for a Windows
    refusal that is not about an open file."""
    if ON_WINDOWS and refusal is None:
        pytest.skip("on Windows the plain unlink of an open file is the refusal itself")
    real_unlink = os.unlink

    def deny(path, *args, **kwargs):
        if ".saving-" in Path(path).name:
            raise refusal(errno.EPERM, "Operation not permitted", os.fspath(path))
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        if refusal is not None:
            patch.setattr(os, "unlink", deny)
        with pytest.raises(OSError) as failed:
            write_staged(tmp_path / "table.csv", _leaky_writer)
    handle = _frames(failed.value)["_leaky_writer"].f_locals.get("handle")
    assert handle is not None and not handle.closed
    handle.close()
    assert len(list(tmp_path.iterdir())) == (0 if refusal is None else 1)


# ================================================================================================
# 3 — has this file changed?
# ================================================================================================

@pytest.fixture
def counted_fingerprints(monkeypatch):
    """Every path ``capture_model_reference`` actually hashed, with an empty cache."""
    workspace._MODEL_FINGERPRINT_CACHE.clear()
    real_fingerprint = workspace.file_fingerprint
    calls: list[Path] = []

    def counted(path, **kwargs):
        calls.append(Path(path))
        return real_fingerprint(path, **kwargs)

    monkeypatch.setattr(workspace, "file_fingerprint", counted)
    yield calls
    workspace._MODEL_FINGERPRINT_CACHE.clear()


def test_on_windows_the_model_cache_follows_the_file_systems_change_time(
        tmp_path, monkeypatch, counted_fingerprints):
    change_time = {"now": 133_000_000_000_000_000}
    monkeypatch.setattr(workspace, "_WINDOWS", True)
    monkeypatch.setattr(_win32, "file_change_time", lambda _path: change_time["now"])
    model = tmp_path / "detector.keras"
    model.write_bytes(b"AAAA")
    first_stat = model.stat()

    first = workspace.capture_model_reference(model)
    assert workspace.capture_model_reference(model) == first
    assert len(counted_fingerprints) == 1
    assert all(change_time["now"] in key for key in workspace._MODEL_FINGERPRINT_CACHE), (
        "the change time is what the key is built on")

    # Same size, modified time put back: all that moves is the change time.
    model.write_bytes(b"BBBB")
    os.utime(model, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns))
    change_time["now"] += 1
    second = workspace.capture_model_reference(model)

    assert len(counted_fingerprints) == 2
    assert first["fingerprint"]["size"] == second["fingerprint"]["size"]
    assert first["fingerprint"]["sha256"] != second["fingerprint"]["sha256"]
    assert workspace.capture_model_reference(model) == second
    assert len(counted_fingerprints) == 2


@pytest.mark.parametrize("answer", ["none", "raises"])
def test_on_windows_a_file_with_no_change_time_is_hashed_every_time(
        tmp_path, monkeypatch, counted_fingerprints, answer):
    """A volume that keeps no change time (FAT) offers nothing that a same-size rewrite
    with a restored modified time would move. No key, no cache: the SHA is repeated."""
    def no_change_time(_path):
        if answer == "raises":
            raise OSError("kernel32 would not say")
        return None

    monkeypatch.setattr(workspace, "_WINDOWS", True)
    monkeypatch.setattr(_win32, "file_change_time", no_change_time)
    model = tmp_path / "detector.keras"
    model.write_bytes(b"AAAA")

    first = workspace.capture_model_reference(model)
    assert first["status"] == "ok"
    assert workspace.capture_model_reference(model) == first
    assert len(counted_fingerprints) == 2
    assert not workspace._MODEL_FINGERPRINT_CACHE


@pytest.mark.skipif(ON_WINDOWS, reason="st_ctime is the creation time on Windows")
def test_off_windows_the_change_token_is_the_inode_change_time(tmp_path):
    model = tmp_path / "detector.keras"
    model.write_bytes(b"AAAA")
    stat = model.stat()
    assert workspace._change_token(model, stat) == stat.st_ctime_ns


# ================================================================================================
# Windows only — the same questions, put to the real kernel
# ================================================================================================

@windows_only
def test_windows_says_a_running_process_is_running_and_leaves_it_running():
    child = _waiting_child()
    try:
        assert _win32.process_is_running(child.pid) is True
        assert child.poll() is None, "being asked about must not end the process"
    finally:
        _finish(child)
    # Exited, with this test still holding its handle: the process object is there, signalled.
    assert _win32.process_is_running(child.pid) is False


@windows_only
def test_windows_says_this_process_and_the_system_process_are_running():
    assert _win32.process_is_running(os.getpid()) is True
    # Pid 4 is "System": it always exists. Whether Windows lets this user open it or
    # refuses (ERROR_ACCESS_DENIED), the answer is "running".
    assert _win32.process_is_running(4) is True


@windows_only
def test_windows_says_an_id_no_process_has_is_not_running():
    assert _win32.process_is_running(0xFFFFFFFC) is False


@windows_only
def test_windows_refuses_to_delete_an_open_file_with_the_code_discard_looks_for(tmp_path):
    target = tmp_path / "held.bin"
    with open(target, "wb") as handle:
        handle.write(b"x")
        with pytest.raises(PermissionError) as refused:
            os.unlink(target)
    assert refused.value.winerror == 32
    assert refused.value.winerror in atomic_write._WINDOWS_STILL_OPEN
    os.unlink(target)


@windows_only
def test_windows_change_time_moves_on_a_rewrite_that_puts_everything_else_back(tmp_path):
    """The fact behind the third failure, and the one the repair stands on: after a rewrite
    at the same size with the modified time restored, nothing ``os.stat`` returns has
    moved — ``st_ctime`` included, because it is the creation time — and the change time
    has."""
    model = tmp_path / "detector.keras"
    model.write_bytes(b"AAAA")
    before_stat = model.stat()
    before = _win32.file_change_time(model)
    assert isinstance(before, int) and before > 0
    assert model.read_bytes() == b"AAAA"
    assert _win32.file_change_time(model) == before, "reading a file is not changing it"

    time.sleep(0.1)
    model.write_bytes(b"BBBB")
    os.utime(model, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
    after_stat = model.stat()

    assert ((after_stat.st_dev, after_stat.st_ino, after_stat.st_size,
             after_stat.st_mtime_ns, after_stat.st_ctime_ns)
            == (before_stat.st_dev, before_stat.st_ino, before_stat.st_size,
                before_stat.st_mtime_ns, before_stat.st_ctime_ns))
    assert _win32.file_change_time(model) > before
    assert _win32.file_change_time(tmp_path / "no such file.keras") is None


@windows_only
def test_windows_change_time_tells_rewrites_ten_milliseconds_apart(tmp_path, capsys):
    """``test_analysis_workspace`` rewrites a model 10 ms after writing it and expects the
    cache to notice. That holds only if the file system's clock moves within 10 ms, which
    this measures instead of assuming. The steps it saw are printed into the run's output.
    In the one run on GitHub's runner so far (2026-12-02) all 100 moved, by 10.2 to
    12.2 ms."""
    rounds = 100
    steps: list[int] = []
    for index in range(rounds):
        model = tmp_path / f"model-{index}.keras"
        model.write_bytes(b"AAAA")
        stat = model.stat()
        before = _win32.file_change_time(model)
        time.sleep(0.01)
        model.write_bytes(b"BBBB")
        os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        steps.append(_win32.file_change_time(model) - before)

    # How finely the clock itself steps: rewrite one file as fast as possible.
    quick = tmp_path / "quick.keras"
    seen: list[int] = []
    for index in range(400):
        quick.write_bytes(b"%04d" % index)
        seen.append(_win32.file_change_time(quick))
    distinct = sorted(set(seen))
    smallest = min((b - a for a, b in zip(distinct, distinct[1:])), default=0)

    unmoved = sum(step <= 0 for step in steps)
    with capsys.disabled():
        print(f"\n[change time] step after a 10 ms pause, in 100 ns: min {min(steps)}, "
              f"median {sorted(steps)[rounds // 2]}, max {max(steps)}, unmoved {unmoved} of "
              f"{rounds}; {len(distinct)} distinct values in 400 quick rewrites, smallest "
              f"step {smallest} x 100 ns")
    # A clock too coarse for a 10 ms pause leaves a large share unmoved: about a third at
    # a 15.6 ms step. A few are printed above and do not fail THIS test, so that its
    # hundred tries are not a hundred chances to lose a release's Windows ZIP. The single
    # rewrite in ``test_analysis_workspace`` still fails when it is the one that misses.
    assert unmoved <= 5, (
        f"{unmoved} of {rounds} rewrites made 10 ms after the first write left the change "
        f"time where it was; smallest step seen between quick rewrites: {smallest} x 100 ns "
        f"({len(distinct)} distinct values in 400)")
