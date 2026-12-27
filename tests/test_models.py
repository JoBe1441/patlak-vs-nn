"""Tests for the networks, training loop and nonlinear 2TCM fit."""

import numpy as np
import pytest
import torch

from src.compartment import ki_true
from src.dataset import Standardizer, make_dataset, simulate_frames
from src.fit_2tcm import fit_2tcm
from src.frames import frame_schedule
from src.input_function import FENG, feng_input
from src.models import CNN1D, MLP, KiRegressor, train_model


@pytest.mark.parametrize("model_class", [MLP, CNN1D])
def test_output_is_one_value_per_curve(model_class):
    assert model_class()(torch.zeros(5, 26)).shape == (5,)


@pytest.mark.parametrize("model_class", [MLP, CNN1D])
def test_training_beats_predicting_the_mean(model_class):
    d = make_dataset(4000, seed=0)
    tr, va, te = d["train"], d["val"], d["test"]
    X, y = d["X"], d["y"]
    reg, hist = train_model(model_class, X[tr], y[tr], X[va], y[va], epochs=10)
    rmse = np.sqrt(np.mean((reg.predict(X[te]) - y[te]) ** 2))
    assert rmse < 0.5 * y[te].std()
    assert hist["val"][-1] < hist["val"][0]


def test_scaling_uses_training_data_only():
    d = make_dataset(500, seed=1)
    tr, va = d["train"], d["val"]
    X, y = d["X"], d["y"]
    reg, _ = train_model(MLP, X[tr], y[tr], X[va] + 100, y[va], epochs=1)
    np.testing.assert_array_equal(reg.x_scaler.mean, Standardizer.fit(X[tr]).mean)


def test_2tcm_fit_recovers_noise_free_parameters():
    t = np.arange(0.0, 60.005, 0.01)
    cp = feng_input(t)
    starts, ends = frame_schedule()
    true = np.array([1.1, 0.5, 0.06])
    ct = simulate_frames(true[None], t, cp, starts, ends)[0]
    fitted = fit_2tcm(ct, t, cp, starts, ends)
    np.testing.assert_allclose(fitted, true, rtol=1e-3)
    assert ki_true(*fitted) == pytest.approx(ki_true(*true), rel=1e-3)


def test_dataset_accepts_shifted_input():
    base = make_dataset(20, seed=2)
    shifted = make_dataset(20, seed=2, input_params={**FENG, "l3": 0.7 * FENG["l3"]})
    assert np.array_equal(base["y"], shifted["y"])
    assert not np.allclose(base["X"], shifted["X"])


@pytest.mark.parametrize("model_class", [MLP, CNN1D])
def test_save_and_load_give_same_predictions(model_class, tmp_path):
    d = make_dataset(200, seed=3)
    X, y = d["X"], d["y"]
    reg, hist = train_model(model_class, X, y, X, y, epochs=1)
    reg.save(tmp_path / "m.pt", hist)
    loaded, loaded_hist = KiRegressor.load(tmp_path / "m.pt")
    np.testing.assert_allclose(loaded.predict(X), reg.predict(X), rtol=1e-6)
    assert loaded_hist == hist
