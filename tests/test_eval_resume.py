from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.tf_saci import stage5a_dev_inference as dev
from fedprime.utils.eval_resume import cached_view, read_cached_view


def test_interrupted_view_is_replaced_without_touching_prior_attempt(tmp_path):
    identity = {"arm":"m2", "client":0, "view":"grid", "model_sha256":"example"}

    def broken(target):
        target[0] = 1
        raise RuntimeError("interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        cached_view(tmp_path, identity, (2,2), np.float32, broken)
    assert read_cached_view(tmp_path, identity, (2,2), np.float32) is None

    def fill(target):
        target[:] = [[.25,.75],[.8,.2]]

    cached = cached_view(tmp_path, identity, (2,2), np.float32, fill)
    np.testing.assert_array_equal(cached, np.array([[.25,.75],[.8,.2]], dtype=np.float32))
    assert len(list(tmp_path.glob("*.npy"))) == 2
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert read_cached_view(tmp_path, {**identity,"model_sha256":"different"}, (2,2), np.float32) is None


def test_fixed_view_predictions_match_and_completed_views_do_not_run_again(tmp_path, monkeypatch):
    data = np.linspace(1, 300, 300, dtype=np.float32).reshape(30,10)
    data /= data.sum(axis=1, keepdims=True)
    order = np.random.default_rng(11).permutation(30)
    images = order.reshape(-1,1)
    labels = np.arange(30) % 10
    views = {name:dev.View(name, images, order, labels[order], width)
             for name,width in (("clean",1),("corrupted",15),("grid",15))}
    monkeypatch.setattr(dev, "probability_batch", lambda torch, model, rows, mean, std:data[rows[:,0]])
    guard = SimpleNamespace(observe=lambda *_:None, set_phase=lambda *_:None)
    torch = SimpleNamespace(inference_mode=nullcontext)
    identity = {"arm":"m2","client":0,"model_sha256":"fixed"}
    plain = dev.evaluate_client(torch, None, views, 8, None, None, guard, probe=False)
    saved = dev.evaluate_client(torch, None, views, 8, None, None, guard, probe=False, resume=(tmp_path,identity))
    for key in views:
        np.testing.assert_array_equal(plain[key],saved[key])
    assert dev.available_views(Path(tmp_path), identity, views) is not None

    def unexpected(*_):
        pytest.fail("Verified views must be reused")

    monkeypatch.setattr(dev, "probability_batch", unexpected)
    resumed = dev.evaluate_client(torch, None, views, 8, None, None, guard, probe=False, resume=(tmp_path,identity))
    for key in views:
        np.testing.assert_array_equal(resumed[key],plain[key])
