"""Friendly column labels while existing scientific callers retain stable keys."""
from PySide6 import QtCore, QtWidgets
from ..core.quantity_display import column_entry, quantity_for, with_recording_unit


class ScientificColumnCombo(QtWidgets.QComboBox):
    """The native plotting API's currentText/setCurrentText still exchange raw keys.

    Qt paints the model's friendly DisplayRole. UserRole and Python accessors carry
    the schema key; labels can change without changing a saved recipe or selection.
    """
    def addItems(self, keys, units=None):  # noqa: N802
        """``units`` is the unit of the current columns (None: as their names spell it)."""
        for key in keys:
            raw, label, tip = column_entry(str(key), with_recording_unit(quantity_for(str(key)), units))
            super().addItem(label, raw)
            self.setItemData(self.count() - 1, tip, QtCore.Qt.ItemDataRole.ToolTipRole)

    def relabel(self, units):
        """Say every entry in ``units``: the entries, their keys and the choice stay put.

        Qt reports a new text on the current entry as a text change: block signals."""
        for index in range(self.count()):
            key = self.selection_key(index)
            _raw, label, tip = column_entry(key, with_recording_unit(quantity_for(key), units))
            self.setItemText(index, label)
            self.setItemData(index, tip, QtCore.Qt.ItemDataRole.ToolTipRole)

    def selection_key(self, index):
        """Raw alias consumed by the shared raising programmatic setter."""
        return str(self.itemData(index) or '')

    def currentText(self):  # noqa: N802
        return str(self.currentData() or '')

    def findText(self, text, flags=QtCore.Qt.MatchFlag.MatchExactly | QtCore.Qt.MatchFlag.MatchCaseSensitive):  # noqa: N802
        index = self.findData(str(text))
        return index if index >= 0 else super().findText(text, flags)

    def setCurrentText(self, text):  # noqa: N802
        index = self.findText(str(text))
        if index >= 0:
            self.setCurrentIndex(index)
