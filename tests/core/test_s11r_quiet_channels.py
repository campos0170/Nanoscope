"""An unused input behind a low-pass holds each of its few codes for many samples, so its values
alone cannot tell it from an idealised trace. Where the file states the size of a stored count
(ABF counts, HDF5 integers, TDMS raw integers) it is dead; where the step can only be estimated
(text, float samples) it stays live but is marked quiet, and the app picks another live current
channel over it. A stored count is not always the converter's step: codes can lie several counts
apart, and then the values show it."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import bessel, sosfilt

import nanoscope  # noqa: F401  -> runs bootstrap.py (import-order discipline)
from nanoscope.core.document import TraceDocument
from nanoscope.core.session import Session
from nanoscope.core.types import (
    ChannelInfo,
    ChannelKind,
    Provenance,
    RecordingMeta,
    SampleRange,
    detect_dead,
    detect_quiet,
    quiet_last,
)
from nanoscope.io.abf import AbfReader
from nanoscope.io.hdf5 import Hdf5Reader
from nanoscope.io.tdms import TdmsReader
from nanoscope.io.text import TextTraceReader

FS = 100_000.0
N = 60_000
LSB = 0.0305                   # the size of one ADC count, in pA


def _idle_counts(n: int = N) -> np.ndarray:
    """An unused input behind a 2 kHz low-pass, in whole ADC counts: a few codes about zero,
    each held for many samples."""
    sos = bessel(4, 2_000.0, fs=FS, output="sos", norm="mag")
    idle = sosfilt(sos, np.random.default_rng(0).normal(0.0, 1.0, n + 2_000))[2_000:]
    return np.round(idle * 0.4 / idle.std()).astype(np.int16)


def _pore_counts(n: int = N) -> np.ndarray:
    x = 10_000.0 + np.random.default_rng(1).normal(0.0, 30.0, n)
    for start in range(5_000, n - 5_000, 4_000):
        x[start:start + 100] -= 4_000.0
    return np.round(x).astype(np.int16)


def _info(index: int, *, quiet: bool = False, dead: bool = False,
          kind: ChannelKind = ChannelKind.CURRENT) -> ChannelInfo:
    return ChannelInfo(index, f"ch{index}", "pA", kind, is_dead=dead, is_quiet=quiet)


# -- the two questions --------------------------------------------------------------------------

def test_a_known_step_condemns_without_asking_the_samples_to_hop():
    x = _idle_counts().astype(np.float32) * np.float32(LSB)
    assert detect_dead(x) == (False, None)                    # estimated: held levels stay live
    dead, reason = detect_dead(x, known_step=LSB)
    assert dead and "no signal" in reason
    assert detect_dead(_pore_counts().astype(np.float32), known_step=1.0) == (False, None)
    assert detect_dead(np.full(1_000, 3.0, np.float32), known_step=1.0) == (False, None)


def test_quiet_is_a_few_steps_from_zero_however_the_step_is_known():
    held = _idle_counts().astype(np.float32) * np.float32(LSB)
    assert detect_quiet(held) and detect_quiet(held, known_step=LSB)
    assert not detect_quiet(_pore_counts().astype(np.float32))
    assert not detect_quiet(np.full(1_000, 3.0, np.float32))   # one value: no step to measure in
    assert not detect_quiet(np.zeros(0, np.float32))


def test_quiet_channels_are_looked_at_last_and_otherwise_keep_their_order():
    channels = [_info(0, quiet=True), _info(1), _info(2, quiet=True), _info(3)]
    assert [c.index for c in quiet_last(channels)] == [1, 3, 0, 2]


# -- the resolver every analysis surface shares ---------------------------------------------------

def _session_with(tmp_path, channels: tuple[ChannelInfo, ...]) -> tuple[Session, str]:
    meta = RecordingMeta(path=tmp_path / "made.csv", format_name="synthetic", n_samples=100,
                         sample_rate_hz=FS, rate_provenance=Provenance.FILE_META,
                         channels=channels)
    session = Session()
    did = session.add_document(TraceDocument(
        meta=meta, channels=tuple(np.zeros(100, np.float32) for _ in channels)))
    return session, did


def test_the_resolver_takes_a_quiet_current_channel_only_when_it_has_no_other(tmp_path):
    session, did = _session_with(tmp_path, (_info(0, quiet=True), _info(1)))
    assert session.resolve_current_channel(did, None) == 1
    assert session.resolve_current_channel(did, 0) == 0, "a selection of it is kept"
    session, did = _session_with(tmp_path, (_info(0, quiet=True), _info(1, dead=True)))
    assert session.resolve_current_channel(did, None) == 0


# -- what each reader reports -----------------------------------------------------------------

class _Abf:
    """Stands for a parsed AxonRawIO: the signal table and the stored samples."""

    def __init__(self, stored: np.ndarray, gains, units, stored_as: str) -> None:
        table = np.array(
            [(f"IN{i}", str(i), unit, gain, 0.0, stored_as)
             for i, (gain, unit) in enumerate(zip(gains, units))],
            dtype=[("name", "U32"), ("id", "U16"), ("units", "U8"), ("gain", "f8"),
                   ("offset", "f8"), ("dtype", "U16")])
        self.header = {"signal_channels": table}
        self._axon_info = None
        self._stored = stored

    def get_signal_size(self, block_index, seg_index):
        return len(self._stored)

    def get_signal_sampling_rate(self):
        return FS

    def get_signal_t_start(self, block_index, seg_index):
        return 0.0

    def block_count(self):
        return 1

    def segment_count(self, block_index):
        return 1

    def get_analogsignal_chunk(self, block_index, seg_index, i_start, i_stop):
        return self._stored[i_start:i_stop]

    def rescale_signal_raw_to_float(self, raw, dtype):
        table = self.header["signal_channels"]
        return raw.astype(dtype) * table["gain"].astype(dtype) + table["offset"].astype(dtype)


def _load_abf(tmp_path, monkeypatch, stored_reader: _Abf):
    path = tmp_path / "stand_in.abf"
    path.write_bytes(b"ABF2" + bytes(64))
    monkeypatch.setattr(AbfReader, "_open_reader", lambda self: stored_reader)
    return AbfReader(path).load().meta.channels


def test_an_abf_idle_input_is_dead_by_the_size_of_one_count(tmp_path, monkeypatch):
    stored = np.column_stack([_idle_counts(), _pore_counts()])
    idle, pore = _load_abf(tmp_path, monkeypatch,
                           _Abf(stored, (LSB, LSB), ("pA", "pA"), "int16"))
    assert idle.is_dead and "no signal" in idle.dead_reason and not idle.is_quiet
    assert not pore.is_dead and not pore.is_quiet


def test_a_float_abf_states_no_step_although_neo_reports_a_gain_of_one(tmp_path, monkeypatch):
    """A float ABF stores the values themselves: its gain is 1, the step of nothing."""
    command = np.repeat(np.arange(8, dtype=np.float32) * 0.1, N // 8)          # 0 .. 0.7 V
    idle = _idle_counts().astype(np.float32) * np.float32(LSB)
    pore = _pore_counts().astype(np.float32) * np.float32(LSB)
    stored = np.column_stack([command, idle, pore])
    command_info, idle_info, pore_info = _load_abf(
        tmp_path, monkeypatch, _Abf(stored, (1.0, 1.0, 1.0), ("V", "pA", "pA"), "float32"))
    assert not command_info.is_dead, "a held command voltage is a signal"
    assert (idle_info.is_dead, idle_info.is_quiet) == (False, True)
    assert (pore_info.is_dead, pore_info.is_quiet) == (False, False)


def test_an_hdf5_integer_dataset_states_a_step_of_one(tmp_path):
    import h5py

    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as h:
        h["time"] = np.arange(N) / FS
        h["current"] = _pore_counts()
        h["conductance"] = _idle_counts()
    channels = {c.name: c for c in Hdf5Reader(path).load().meta.channels}
    assert channels["conductance"].is_dead
    assert not channels["current"].is_dead and not channels["current"].is_quiet


def test_a_tdms_channel_of_raw_counts_states_the_step_its_scaling_gives(tmp_path):
    from nptdms import ChannelObject, TdmsWriter

    def scaled(name, counts, extra=None):
        properties = {"wf_increment": 1.0 / FS, "wf_samples": counts.size, "unit_string": "pA",
                      "NI_Number_Of_Scales": 1, "NI_Scaling_Status": "unscaled",
                      "NI_Scale[0]_Scale_Type": "Linear", "NI_Scale[0]_Linear_Slope": LSB,
                      "NI_Scale[0]_Linear_Y_Intercept": 0.0,
                      "NI_Scale[0]_Linear_Input_Source": 0xFFFFFFFF}
        return ChannelObject("rec", name, counts, properties={**properties, **(extra or {})})

    path = tmp_path / "raw.tdms"
    with TdmsWriter(str(path)) as writer:
        writer.write_segment([
            scaled("idle", _idle_counts()), scaled("pore", _pore_counts()),
            ChannelObject("rec", "volts", _idle_counts().astype(np.float64) * LSB,
                          properties={"wf_increment": 1.0 / FS, "unit_string": "pA"})])
    idle, pore, floats = TdmsReader(path).load().meta.channels
    assert idle.is_dead and "no signal" in idle.dead_reason
    assert not pore.is_dead and not pore.is_quiet
    assert (floats.is_dead, floats.is_quiet) == (False, True), "floats state no step"


def _noise_codes(n: int = N) -> np.ndarray:
    """An unused input with no low-pass: a converter's codes hopping about zero."""
    return np.clip(np.round(np.random.default_rng(0).normal(0.0, 1.0, n)), -3, 3).astype(np.int64)


def _write_counts(path, segments, slope: float) -> None:
    """A TDMS of raw counts with a linear scaling; ``segments`` is a list of {name: counts}."""
    from nptdms import ChannelObject, TdmsWriter

    def channel(name, counts):
        return ChannelObject("rec", name, counts, properties={
            "wf_increment": 1.0 / FS, "unit_string": "pA",
            "NI_Number_Of_Scales": 1, "NI_Scaling_Status": "unscaled",
            "NI_Scale[0]_Scale_Type": "Linear", "NI_Scale[0]_Linear_Slope": slope,
            "NI_Scale[0]_Linear_Y_Intercept": 0.0,
            "NI_Scale[0]_Linear_Input_Source": 0xFFFFFFFF})

    with TdmsWriter(str(path)) as writer:
        for segment in segments:
            writer.write_segment([channel(name, counts) for name, counts in segment.items()])


def test_codes_several_stored_counts_apart_are_still_noise():
    for apart in (4, 256):                      # 14 bits left-justified in 16, 24 in 32
        x = (_noise_codes() * apart).astype(np.float32)
        dead, reason = detect_dead(x, known_step=1.0)
        assert dead and f"quantisation step {apart} " in reason, reason
    stairs = np.repeat(np.arange(-100, 101, 20, dtype=np.float32), 400)
    assert detect_dead(stairs, known_step=1.0) == (False, None), "a held staircase of integers"
    with_gaps = np.array([0.0, 4.0, np.nan] * 100, np.float32)
    assert detect_dead(with_gaps, known_step=1.0) == (False, None), "NaN condemns nothing"


def test_quiet_is_measured_in_the_wider_of_the_two_steps():
    held = (_idle_counts() * 16).astype(np.float32)         # held codes, 16 stored counts apart
    assert np.abs(held).max() > 8.0, "further than 8 stored counts from zero"
    assert detect_quiet(held, known_step=1.0)
    assert detect_dead(held, known_step=1.0) == (False, None), "held, so not condemned"


@pytest.mark.parametrize("apart, stored_as", [(4, np.int16), (256, np.int32)])
def test_left_justified_tdms_and_hdf5_idle_inputs_are_dead(tmp_path, apart, stored_as):
    import h5py

    idle = (_noise_codes() * apart).astype(stored_as)
    pore = (_pore_counts().astype(np.int64) * apart).astype(np.int32)
    path = tmp_path / "raw.tdms"
    _write_counts(path, [{"idle": idle, "pore": pore}], LSB / apart)
    idle_info, pore_info = TdmsReader(path).load().meta.channels
    assert idle_info.is_dead and "no signal" in idle_info.dead_reason
    assert not pore_info.is_dead and not pore_info.is_quiet

    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as h:
        h["time"] = np.arange(N) / FS
        h["current"] = pore
        h["voltage"] = idle
    channels = {c.name: c for c in Hdf5Reader(path).load().meta.channels}
    assert channels["voltage"].is_dead
    assert not channels["current"].is_dead and not channels["current"].is_quiet


def test_the_tdms_step_is_found_however_late_the_counts_first_vary(tmp_path):
    flat = np.zeros(30_000, np.int16)                   # longer than the dead probe looks at
    late = flat.copy()
    late[25_000:25_010] = 1
    late[28_000:28_010] = -1
    for name, segments in (("one", [{"idle": np.concatenate([flat, late])}]),
                           ("appended", [{"idle": flat}, {"idle": flat}, {"idle": late}])):
        path = tmp_path / f"{name}.tdms"
        _write_counts(path, segments, LSB)
        [idle] = TdmsReader(path).load().meta.channels
        assert idle.is_dead and "no signal" in idle.dead_reason, (name, idle)
    [window] = TdmsReader(path).load(sample_range=SampleRange(50_000, 90_000)).meta.channels
    assert window.is_dead, "a loaded window is judged on its own samples"


def test_a_text_file_keeps_a_held_idle_channel_live_and_marks_it_quiet(tmp_path):
    idle = _idle_counts().astype(np.float64) * LSB
    pore = _pore_counts().astype(np.float64) * LSB
    path = tmp_path / "two.csv"
    path.write_text("time_s,current_unused,current_pore\n" + "".join(
        f"{i / FS:.5f},{idle[i]:.4f},{pore[i]:.4f}\n" for i in range(N)), encoding="utf-8")
    unused, used = TextTraceReader(path).load().meta.channels
    assert (unused.is_dead, unused.is_quiet) == (False, True)
    assert (used.is_dead, used.is_quiet) == (False, False)
