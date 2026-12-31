"""Checks on synthetic sheets only; no scroll data is needed. Run: pytest"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import surface_postproc as sp


def test_selftest():
    sp.selftest()


def test_empty_volume_stays_empty():
    assert not sp.clean(np.zeros((16, 16, 16), np.float32)).any()


def test_clean_sheet_is_unchanged():
    prob = np.zeros((24, 40, 40), np.float32)
    prob[10:13] = 0.9
    assert np.array_equal(sp.clean(prob), prob > 0.5)


def test_touching_sheets_are_not_separated():
    """Known limit: two sheets joined by a bridge stay one part."""
    prob = np.zeros((32, 40, 40), np.float32)
    prob[8:11], prob[15:18] = 0.9, 0.9
    prob[11:15, 18:22, 18:22] = 0.9
    assert ndi.label(sp.clean(prob), sp.CONN26)[1] == 1
