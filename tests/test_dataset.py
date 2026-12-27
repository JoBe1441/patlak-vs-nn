"""Tests for dataset generation, split and normalization."""

import numpy as np

from src.compartment import ki_true, tissue_tac
from src.dataset import (
    Standardizer,
    load_dataset,
    make_dataset,
    sample_params,
    save_dataset,
    simulate_frames,
)
from src.frames import frame_average, frame_schedule
from src.input_function import feng_input


def test_sample_params_exact_count_and_positive():
    p = sample_params(np.random.default_rng(0), 20_000)
    assert p.shape == (20_000, 3)
    assert np.all(p > 0)


def test_batch_simulation_matches_tissue_tac():
    """The fast batch version must equal the per-curve convolution."""
    t = np.arange(0.0, 60.005, 0.01)
    cp = feng_input(t)
    starts, ends = frame_schedule()
    params = sample_params(np.random.default_rng(1), 20)
    expected = [
        frame_average(t, tissue_tac(t, cp, *p), starts, ends) for p in params
    ]
    np.testing.assert_allclose(
        simulate_frames(params, t, cp, starts, ends), expected, rtol=1e-9
    )


def test_dataset_shapes_labels_and_split():
    d = make_dataset(1000, seed=2)
    assert d["X"].shape == (1000, 26)
    assert np.all(np.isfinite(d["X"]))
    np.testing.assert_allclose(d["y"], ki_true(*d["params"].T), rtol=1e-6)
    assert set(np.unique(d["sc"])) == {0.1, 0.3, 1.0}
    assert [len(d[k]) for k in ("train", "val", "test")] == [800, 100, 100]
    all_idx = np.concatenate([d["train"], d["val"], d["test"]])
    assert np.array_equal(np.sort(all_idx), np.arange(1000))


def test_dataset_is_reproducible():
    a, b, c = (make_dataset(200, seed=s) for s in (3, 3, 4))
    assert np.array_equal(a["X"], b["X"])
    assert not np.array_equal(a["X"], c["X"])


def test_standardizer_on_training_data():
    d = make_dataset(1000, seed=5)
    X_train = d["X"][d["train"]].astype(float)
    scaler = Standardizer.fit(X_train)
    Z = scaler.transform(X_train)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-9)
    np.testing.assert_allclose(scaler.inverse(Z), X_train)


def test_save_and_load(tmp_path):
    d = make_dataset(50, seed=6)
    save_dataset(tmp_path / "data" / "sim.npz", d)
    loaded = load_dataset(tmp_path / "data" / "sim.npz")
    assert loaded.keys() == d.keys()
    assert all(np.array_equal(loaded[k], d[k]) for k in d)
