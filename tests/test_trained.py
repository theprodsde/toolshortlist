# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""DiagonalAdapter / train_diagonal unit tests (opt-in seam)."""
import math

import pytest

from toolshortlist.trained import DiagonalAdapter, train_diagonal


def test_identity_adapter_is_plain_cosine_dot():
    a = DiagonalAdapter(weights=(1.0, 1.0))
    assert a.score((0.6, 0.8), (1.0, 0.0)) == pytest.approx(0.6)
    assert a.apply_tool((2.0, 3.0)) == (2.0, 3.0)


def test_dim_mismatch_rejected():
    a = DiagonalAdapter(weights=(1.0, 2.0))
    with pytest.raises(ValueError):
        a.score((1.0,), (1.0, 0.0))
    with pytest.raises(ValueError):
        DiagonalAdapter(weights=(math.inf,))


def test_training_learns_relevant_dimension():
    # Dim 0 separates gold from negative; dim 1 is noise both share.
    examples = []
    for i in range(20):
        q = (1.0, 0.5)
        gold = [(0.9, 0.4)]
        neg = [(0.1, 0.9)]
        examples.append((q, gold, neg))
    a = train_diagonal(examples, lam=0.001, epochs=200)
    assert a.weights[0] > a.weights[1]
    assert a.score((1.0, 0.5), (0.9, 0.4)) > a.score((1.0, 0.5), (0.1, 0.9))


def test_round_trip_dict():
    a = DiagonalAdapter(weights=(0.5, -1.25, 2.0))
    assert DiagonalAdapter.from_dict(a.to_dict()) == a


def test_training_rejects_empty():
    with pytest.raises(ValueError):
        train_diagonal([])


def test_training_rejects_bad_gold_weights():
    examples = [((1.0, 0.5), [(0.9, 0.4)], [(0.1, 0.9)])]
    with pytest.raises(ValueError, match="gold_weights"):
        train_diagonal(examples, gold_weights=[])
    with pytest.raises(ValueError, match="gold_weights"):
        train_diagonal(examples, gold_weights=[[-1.0]])
    with pytest.raises(ValueError, match="non-empty"):
        train_diagonal([((), [()], [()])])
