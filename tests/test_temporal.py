import numpy as np
import pandas as pd
from train import split_data, precision_at_recall, threshold_at_fpr


def test_no_timestamp_overlap():
    data = pd.DataFrame({"Time": np.arange(101) // 3, "Class": np.arange(101) % 2})
    a, b, c = split_data(data.sample(frac=1, random_state=42))
    assert len(a) + len(b) + len(c) == len(data)
    assert a.Time.max() < b.Time.min() <= b.Time.max() < c.Time.min()


def test_threshold_and_recall():
    y = [1, 0, 1, 0]
    scores = [.9, .3, .8, .1]
    assert precision_at_recall(y, scores) == 1
    assert threshold_at_fpr(y, scores) == .8


def test_review_queue():
    from export_review import counts
    index, rows = counts(np.array([.3, .1, .9]), np.array([1, 1, 0]), .3)
    assert rows[index] == [.3, 1, 1]
    assert all(a[1] >= b[1] and a[2] >= b[2] for a, b in zip(rows, rows[1:]))
