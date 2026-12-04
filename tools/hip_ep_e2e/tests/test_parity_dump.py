#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Coverage for the pure logic in parity_dump.py. The module imports
onnxruntime_genai, whose wheel is cp314-only and absent here, so it is stubbed:
nothing under test touches it."""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.modules.setdefault("onnxruntime_genai", types.ModuleType("onnxruntime_genai"))
import parity_dump  # noqa: E402


def test_a_full_sequence_export_is_sampled_evenly():
    idx = parity_dump.prefill_rows(1024, 1024)
    assert len(idx) == parity_dump.SAMPLE
    assert idx[0] == 0 and idx[-1] == 1023
    assert (np.diff(idx) > 0).all()


def test_an_export_returning_only_the_last_position_compares_that_one():
    # Qwen3.8-Flash-Next's export emits logits for the final position alone, so
    # requiring one row per token rejected the model outright. That row is still
    # the whole prefill's output, so it is worth comparing; the decode path,
    # which reads the last row of each step, is unaffected either way.
    idx = parity_dump.prefill_rows(1, 1024)
    assert idx.tolist() == [0]


def test_argmax_ignores_slots_the_model_never_wrote():
    # np.argmax returns the first nan's index, so on Qwen3.8-Flash-Next -- which
    # leaves 77% of its vocab slots unwritten -- both sides agreed on the same
    # meaningless slot and parity's top-1 read 1.0000 while comparing nothing.
    row = np.array([[np.nan, 1.0, np.nan, 7.0, 2.0]])
    assert parity_dump.written_argmax(row).tolist() == [3]


def test_argmax_is_unchanged_when_every_slot_is_written():
    row = np.array([[1.0, 7.0, 2.0], [5.0, 1.0, 0.0]])
    assert parity_dump.written_argmax(row).tolist() == row.argmax(-1).tolist()


def test_any_other_row_count_is_still_refused():
    with pytest.raises(SystemExit, match="7 of 1024"):
        parity_dump.prefill_rows(7, 1024)
