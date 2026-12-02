"""The new displayed unit never changes any seconds-valued caller contract."""
from decimal import Decimal
import random

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from nanoscope.gui.time_controls import SecondsSpinBox, rescale_time_text


def test_seconds_spin_text_entry_paste_and_signal_are_inverse(qtbot):
    spin = SecondsSpinBox()
    qtbot.addWidget(spin)
    spin.setDecimals(6)
    spin.setRange(-2, 2)
    spin.setSingleStep(.001)
    spin.setValue(.05)
    assert spin.value() == .05 and spin.text().strip() == '50.000 ms'
    values = []
    spin.valueChanged.connect(values.append)
    spin.lineEdit().setText('125.250 ms')
    spin.interpretText()
    assert spin.value() == .12525 and values[-1] == .12525
    spin.stepUp()
    assert spin.value() == .12625
    spin.lineEdit().setText('−5.000 ms')
    spin.interpretText()
    assert spin.value() == -.005
    assert spin.valueFromText('') == -.005


def test_seconds_spin_bounds_precision_sentinels_and_locale(qtbot):
    spin = SecondsSpinBox()
    qtbot.addWidget(spin)
    spin.setDecimals(7)
    spin.setRange(0, .1)
    spin.setValue(.0000001)
    assert spin.text().strip() == '0.0001 ms'
    assert spin.validate('100.0000 ms', 8)[0] == QtGui.QValidator.Acceptable
    assert spin.validate('1000.0000 ms', 9)[0] != QtGui.QValidator.Acceptable
    spin.setSpecialValueText('Off')
    spin.setValue(0)
    assert spin.text() == 'Off'
    spin.setSpecialValueText('')
    spin.setLocale(QtCore.QLocale(QtCore.QLocale.German))
    spin.lineEdit().setText('12,5000 ms')
    spin.interpretText()
    assert spin.value() == .0125
    assert spin.text().endswith(' ms')
    assert isinstance(spin, QtWidgets.QDoubleSpinBox)


def ordinary_decimal(rng):
    """A decimal of up to 15 significant digits as a person writes it: plain notation, nothing after the point that is a zero."""
    digits = ''.join(rng.choice('0123456789') for _ in range(rng.randint(1, 15))).lstrip('0').rstrip('0') or '7'
    return format(Decimal(digits).scaleb(rng.randint(-9, 6)), 'f')


def test_rescale_time_text_moves_the_decimal_point_and_adds_no_digits():
    for ms, s in (('500', '0.5'), ('300', '0.3'), ('12345', '12.345'), ('0.3', '0.0003'), ('0.03', '0.00003'), ('1500.25', '1.50025'),
                  ('0', '0'), ('1', '0.001'), ('123456789012345', '123456789012.345'),
                  ('0.000123456789012345', '0.000000123456789012345')):
        assert rescale_time_text(ms, .001) == s, (ms, s)
        assert rescale_time_text(s, 1000.) == ms, (ms, s)
    assert rescale_time_text('500:700', .001, intervals=True) == '0.5:0.7'
    assert rescale_time_text('0.3:0.7', .001, intervals=True) == '0.0003:0.0007'
    assert rescale_time_text('100:200; 300:400', .001, intervals=True) == '0.1:0.2; 0.3:0.4'
    # digits past the 15th are the rounding of an earlier pass, not something that was typed
    assert rescale_time_text('0.5:0.70000000000000007', 1000., intervals=True) == '500:700'
    assert rescale_time_text('0.00029999999999999997', 1000.) == '0.3'


def test_rescale_time_text_gives_back_what_was_typed_for_any_ordinary_decimal():
    rng = random.Random(20261130)
    for _ in range(4000):
        text = ordinary_decimal(rng)
        assert rescale_time_text(rescale_time_text(text, .001), 1000.) == text, text   # typed in ms, saved in s, shown in ms
        assert rescale_time_text(rescale_time_text(text, 1000.), .001) == text, text   # saved in s, shown in ms, saved in s


def test_rescale_time_text_hands_on_the_nearest_number_within_one_ulp_of_the_old_conversion():
    # 8661d35 gave ms text back as x * .001 printed with 17 digits: up to one ulp above the number that was typed.
    rng = random.Random(20261201)
    off = 0
    for _ in range(4000):
        ms = ordinary_decimal(rng)
        new = float(rescale_time_text(ms, .001))
        assert new == float(Decimal(ms) / 1000), ms
        old = float(format(float(ms) * .001, '.17g'))
        assert abs(new - old) <= np.spacing(new), ms
        off += old != new
    assert off   # the old conversion was one ulp away for some of them: that is the whole change


def test_rescale_time_text_keeps_separators_blanks_and_invalid_tokens():
    assert rescale_time_text('', 1000.) == '' and rescale_time_text('  ', 1000.) == '  '
    assert rescale_time_text(' 0.5 : 0.7 ; 0.1:0.2', 1000., intervals=True) == ' 500 : 700 ; 100:200'
    assert rescale_time_text('1:abc;;  ', .001, intervals=True) == '0.001:abc;;  '
    assert rescale_time_text('1:2', 1000.) == '1:2'   # without intervals a colon makes the whole text one invalid token
    assert rescale_time_text('\u22125', 1000.) == '-5000'
    for invalid in ('abc', '1_0', 'nan', 'inf', '1,5', '\u0663'):
        assert rescale_time_text(invalid, 1000.) == invalid, invalid
    with pytest.raises(ValueError, match='finite display range'):
        rescale_time_text('1e308', 1000.)
