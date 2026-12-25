from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.session import Session
from ..core.types import ChannelInfo, Provenance, RecordingMeta
from .inspector_widgets import Disclosure

__all__ = ["FileInfoPanel"]


def _prov(p: Provenance) -> str:
    return p.value


class FileInfoPanel(QtWidgets.QWidget):
    """Read-only view of a document's RecordingMeta: the FACTS the reader reported, verbatim.
    Unknown sample rate is shown plainly as "unknown" — NEVER a fabricated 50 kHz. Every notes/
    issues entry is surfaced here rather than in a modal.

    Two cells are LIVE rather than as-loaded, and both keep the file's own word on screen:
    the Issues box merges what the current calibration did to each channel, and the
    Channels table's Kind column reads what the channel is TREATED AS (``Session.
    effective_kind``) with the header's word in parentheses when the user's override
    differs from it -- ``current (file says unknown)``. See :meth:`_kind_label` for why.
    """

    #: The recording's file name, whenever it changes (the Inspector's header shows it).
    titleChanged = QtCore.Signal(str)

    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self._session = session
        self._doc_id: str | None = None

        self._build_ui()

        session.documentOpened.connect(self._on_document_opened)
        session.documentClosed.connect(self._on_document_closed)
        session.calibrationChanged.connect(lambda d, _c: self._refresh_if(d))
        session.acquisitionBandwidthChanged.connect(lambda d, _c: self._refresh_if(d))
        session.sampleRateChanged.connect(self._refresh_if)
        self._show_empty()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self._title = QtWidgets.QLabel("No recording")
        # PLAIN TEXT, EXPLICITLY -- for the reason spelled out at the field labels below.
        # The title is the recording's own file NAME, straight off the path.
        self._title.setTextFormat(QtCore.Qt.PlainText)
        self._title.setStyleSheet("font-weight:600; font-size:13px;")
        self._title.setWordWrap(True)
        root.addWidget(self._title)
        # The three facts asked for most, and a voltage the reader only guessed; every fact
        # is under File details.
        self._summary = QtWidgets.QLabel("—")
        self._summary.setTextFormat(QtCore.Qt.PlainText)
        self._summary.setWordWrap(True)
        root.addWidget(self._summary)
        details = QtWidgets.QWidget()
        facts = QtWidgets.QVBoxLayout(details)
        facts.setContentsMargins(12, 0, 0, 0)

        self._form = QtWidgets.QFormLayout()
        self._form.setLabelAlignment(QtCore.Qt.AlignRight)
        self._form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self._fields: dict[str, QtWidgets.QLabel] = {}
        for key in ("Path", "Format", "Samples", "Duration", "Sample rate", "t₀",
                    "Loaded range", "Nominal voltage"):
            lbl = QtWidgets.QLabel("—")
            # PLAIN TEXT, EXPLICITLY. THIS PANEL'S WHOLE JOB is "the FACTS the reader
            # reported, verbatim", and half of these rows carry a string this app did not
            # author -- the path the user chose, the format name the reader supplied. A
            # QLabel left at Qt::AutoText runs mightBeRichText() over what it is handed and
            # parses it as HTML, so a recording saved as `run<b>3.abf` would be shown under
            # a name that is not its name, with the '<b>' and everything after it swallowed
            # or restyled -- silently, and in the one panel whose contract is verbatim.
            # Declared once here rather than escaped at each of the seven setText calls,
            # which is the version that cannot go stale when an eighth row is added.
            lbl.setTextFormat(QtCore.Qt.PlainText)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self._fields[key] = lbl
            self._form.addRow(key, lbl)
        facts.addLayout(self._form)

        facts.addWidget(self._section("Channels"))
        self._table = QtWidgets.QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Name", "Units", "Kind", "State"])
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self._table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self._table.setMaximumHeight(160)
        facts.addWidget(self._table)

        self._bandwidth = QtWidgets.QLabel()
        self._bandwidth.setTextFormat(QtCore.Qt.PlainText)
        self._bandwidth.setWordWrap(True)
        facts.addWidget(self._bandwidth)
        self._edit_bandwidth = QtWidgets.QPushButton("Acquisition bandwidth…")
        self._edit_bandwidth.clicked.connect(self._open_bandwidth)
        facts.addWidget(self._edit_bandwidth)
        self.details = Disclosure(
            "File details", details, settings_key="inspector/file_details_open")
        root.addWidget(self.details)
        self._edit_rate = QtWidgets.QPushButton("Sample rate / time unit…")
        self._edit_rate.setToolTip(
            "Declare this recording's time base — the unit its time column is in, or its "
            "sample rate — when the file does not say or says it wrongly. Saved with the "
            "project; the raw file is never modified.")
        self._edit_rate.clicked.connect(self._open_rate)
        root.insertWidget(root.indexOf(self.details), self._edit_rate)

        self._notes_head = self._section("Notes")
        root.addWidget(self._notes_head)
        self._notes = QtWidgets.QPlainTextEdit()
        self._notes.setReadOnly(True)
        self._notes.setMaximumHeight(90)
        root.addWidget(self._notes)

        self._issues_head = self._section("Issues")
        root.addWidget(self._issues_head)
        self._issues = QtWidgets.QPlainTextEdit()
        self._issues.setReadOnly(True)
        self._issues.setMaximumHeight(90)
        root.addWidget(self._issues)

        root.addStretch(1)

    @staticmethod
    def _section(text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet("color:#8b9199; font-weight:600; margin-top:4px;")
        return lbl

    # -- external API -----------------------------------------------------------------------------
    def title_text(self) -> str:
        return self._title.text()

    def set_title_shown(self, on: bool) -> None:
        """The file name over the facts. Off where a header above already names the file."""
        self._title.setVisible(bool(on))

    def set_document(self, doc_id: str) -> None:
        if not self._session.has_document(doc_id):
            self._show_empty()
            return
        self._doc_id = doc_id
        self._render(self._session.document(doc_id).meta)

    # -- rendering --------------------------------------------------------------------------------
    def _render(self, meta: RecordingMeta) -> None:
        self._title.setText(meta.path.name)
        self._fields["Path"].setText(str(meta.path))
        self._fields["Format"].setText(meta.format_name)
        self._fields["Samples"].setText(f"{meta.n_samples:,}")

        if meta.duration_s is None:
            self._fields["Duration"].setText("unknown (no sample rate)")
        else:
            self._fields["Duration"].setText(f"{meta.duration_s * 1000:.6g} ms")

        if meta.sample_rate_hz is None:
            self._fields["Sample rate"].setText("unknown  ·  x-axis is in samples")
        else:
            self._fields["Sample rate"].setText(
                f"{meta.sample_rate_hz:,.6g} Hz  ·  {_prov(meta.rate_provenance)}"
                + self._rate_as_read_suffix(meta))

        if meta.sample_rate_hz is None and meta.refused_rate_hz is not None:
            # The time base was refused as a clock, so this number is the column's first
            # value AS WRITTEN, in a unit the file does not declare — never 'seconds'.
            self._fields["t₀"].setText(f"{meta.t0_s:,.6g} as written (unit undeclared)")
        else:
            self._fields["t₀"].setText(f"{meta.t0_s * 1000:.6g} ms")

        if meta.loaded_range is None:
            self._fields["Loaded range"].setText("whole file")
        else:
            self._fields["Loaded range"].setText(
                f"samples {meta.loaded_range.start:,}–{meta.loaded_range.stop:,}")

        if meta.nominal_voltage_mV is None:
            self._fields["Nominal voltage"].setText("—")
        else:
            self._fields["Nominal voltage"].setText(
                f"{meta.nominal_voltage_mV:.6g} mV  ·  {_prov(meta.voltage_provenance)}")
        # Filename-derived voltage is unreliable — flag it.
        self._fields["Nominal voltage"].setStyleSheet(
            "color:#FFB74D;" if meta.voltage_provenance is Provenance.FILENAME else "")

        self._table.setRowCount(len(meta.channels))
        for r, info in enumerate(meta.channels):
            state = "live"
            if info.is_dead:
                state = f"dead — {info.dead_reason}" if info.dead_reason else "dead"
            kind_text, kind_tip = self._kind_label(info)
            cells = [info.name, info.raw_units or "—", kind_text, state]
            for c, val in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(val)
                if info.is_dead:
                    item.setForeground(QtGui.QBrush(QtGui.QColor("#7a828b")))
                if c == 2:
                    item.setToolTip(kind_tip)
                if c == 3 and info.is_dead:
                    item.setToolTip(info.dead_reason or "")
                self._table.setItem(r, c, item)

        parts = ["sample rate unknown" if meta.sample_rate_hz is None
                 else f"{meta.sample_rate_hz:,.6g} Hz"]
        if meta.duration_s is not None:
            parts.append(f"{meta.duration_s:,.4g} s" if meta.duration_s >= 1
                         else f"{meta.duration_s * 1000:.4g} ms")
        parts.append(f"{len(meta.channels)} channel{'' if len(meta.channels) == 1 else 's'}")
        if meta.nominal_voltage_mV is not None:
            guessed = (" (from the file name)"
                       if meta.voltage_provenance is Provenance.FILENAME else "")
            parts.append(f"{meta.nominal_voltage_mV:.6g} mV{guessed}")
        self._summary.setText(" · ".join(parts))

        self._notes.setPlainText("\n".join(meta.notes) if meta.notes else "(none)")
        self._show_box(self._notes_head, self._notes, bool(meta.notes))
        from ..core.acquisition import describe_bandwidth
        self._edit_bandwidth.setEnabled(self._doc_id is not None)
        self._edit_rate.setEnabled(self._doc_id is not None)
        self._bandwidth.setText("Acquisition low-pass (metadata only):\n" + "\n".join(
            f"{info.name}: {describe_bandwidth(self._session.acquisition_bandwidth(self._doc_id, info.index))}"
            for info in meta.channels))
        # meta.issues describes the recording AS LOADED. Everything that reads a channel
        # reads the CALIBRATED array, and a calibration can ruin one — a gain that overflows
        # float32 leaves 2,420 non-finite samples in the owner's real ABF with meta.issues
        # empty. Two panels used to send the user here for exactly that case and this box
        # said "(none)". It is the same box; it now holds both halves.
        issues = tuple(meta.issues) + self._calibration_issues()
        has_issues = bool(issues)
        self._issues.setPlainText("\n".join(issues) if has_issues else "(none)")
        self._issues.setStyleSheet("color:#FFB74D;" if has_issues else "")
        self._show_box(self._issues_head, self._issues, has_issues)
        self.titleChanged.emit(self._title.text())

    @staticmethod
    def _show_box(head: QtWidgets.QLabel, box: QtWidgets.QWidget, on: bool) -> None:
        """A box with nothing in it is not shown."""
        head.setVisible(on)
        box.setVisible(on)

    def _kind_label(self, info: ChannelInfo) -> tuple[str, str]:
        """The Kind cell and its tooltip: what the channel is TREATED AS, everywhere
        (``Session.effective_kind`` -- the user's Calibration-panel override when there is
        one, else the header), with the header's own word kept in parentheses when the two
        differ: ``current (file says unknown)``.

        This panel's contract is "the facts the reader reported, verbatim", and the header's
        word IS kept -- but printing it ALONE made this the one surface out of step with
        every other on screen. Measured on a 2 s CSV of the owner's -700 mV recording with
        neutral column headers (both channels ``unknown``), after "Treat this channel as:
        current" + pA + gain 2.5 was committed through the real Apply button: the
        Calibration panel's title read ``Untitled · current (file says unknown)``, the
        Analysis panel's title the same, the chip ``✓ Gain set: ×2.5 → pA``, the rail
        offered DETECT -- and this table read Kind = ``unknown`` for both channels, before
        and after the detection, with no mention of the override. It is the panel a user
        opens to check what a channel IS, and it was the one that still said the header
        alone. Same shape as the two sibling titles (``calibration_panel._populate``,
        ``analysis_panel._kind_label``) so the three read alike; the header's word is
        always on screen, so the override is visibly an override.
        """
        header = info.kind
        if self._doc_id is None or not self._session.has_document(self._doc_id):
            return header.value, ""
        kind = self._session.effective_kind(self._doc_id, info.index)
        if kind is header:
            return header.value, ""
        return (f"{kind.value} (file says {header.value})",
                f"Your Calibration-panel override: the file declares this channel "
                f"'{header.value}'; it is treated as '{kind.value}' everywhere "
                f"(panes, detection, the workflow strip).")

    def _open_bandwidth(self) -> None:
        if self._doc_id is None or not self._session.has_document(self._doc_id):
            return
        from .acquisition_dialog import AcquisitionBandwidthDialog
        AcquisitionBandwidthDialog(self._session, self._doc_id, self).exec()

    def _open_rate(self) -> None:
        if self._doc_id is None or not self._session.has_document(self._doc_id):
            return
        from .sample_rate_dialog import SampleRateDialog
        SampleRateDialog(self._session, self._doc_id, self).exec()

    def _rate_as_read_suffix(self, meta: RecordingMeta) -> str:
        """``  (file: 100 Hz · measured)`` after a user-declared rate — the same shape as
        the Kind column's ``current (file says unknown)``: the override is visibly an
        override, and the reader's own word is never off the screen."""
        if (meta.rate_provenance is not Provenance.USER or self._doc_id is None
                or not self._session.has_document(self._doc_id)):
            return ""
        from ..core.segment import SegmentDocument
        if isinstance(self._session.document(self._doc_id), SegmentDocument):
            # Cut from a declared parent: its "as read" IS the declared clock, so the
            # suffix would repeat the override and claim a file said "user".
            return "  (follows the recording it was cut from)"
        read = self._session.time_base_as_read(self._doc_id)
        if read.sample_rate_hz is None:
            return "  (file: unknown)"
        return f"  (file: {read.sample_rate_hz:,.6g} Hz · {_prov(read.rate_provenance)})"

    def _calibration_issues(self) -> tuple[str, ...]:
        """What the current calibration did to each channel of the shown document."""
        if self._doc_id is None or not self._session.has_document(self._doc_id):
            return ()
        out: list[str] = []
        for info in self._session.document(self._doc_id).meta.channels:
            try:
                out.extend(self._session.calibration_issues(self._doc_id, info.index))
            except (KeyError, TypeError, ValueError):
                continue
        return tuple(out)

    def _on_document_opened(self, doc_id: str) -> None:
        # Follow the newly opened document (it is about to become the selection anyway).
        self.set_document(doc_id)

    def _on_document_closed(self, doc_id: str) -> None:
        if self._doc_id == doc_id:
            self._show_empty()

    def _refresh_if(self, doc_id: str) -> None:
        if self._doc_id == doc_id:
            self._render(self._session.document(doc_id).meta)

    def _show_empty(self) -> None:
        self._doc_id = None
        self._title.setText("No recording")
        self._summary.setText("—")
        self._show_box(self._notes_head, self._notes, False)
        self._show_box(self._issues_head, self._issues, False)
        self.titleChanged.emit(self._title.text())
        for lbl in self._fields.values():
            lbl.setText("—")
        self._table.setRowCount(0)
        self._bandwidth.clear()
        self._edit_bandwidth.setEnabled(False)
        self._edit_rate.setEnabled(False)
        self._notes.setPlainText("")
        self._issues.setPlainText("")
