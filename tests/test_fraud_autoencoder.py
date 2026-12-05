"""Tests for step 4b: the autoencoder learns "normal" and gives a higher error to points far from it."""

import numpy as np
import pytest


def test_autoencoder_flags_points_unlike_its_training_data():
    pytest.importorskip("torch")  # skipped where PyTorch is not installed
    from fincrime.fraud.autoencoder import reconstruction_error, train_autoencoder

    rng = np.random.default_rng(0)
    # "normal" payments live near a 2-D plane inside 10 dimensions; anomalies do not
    basis = rng.normal(size=(2, 10))
    normal = (rng.normal(size=(3000, 2)) @ basis + 0.05 * rng.normal(size=(3000, 10))).astype(np.float32)
    anomalies = rng.normal(scale=2.0, size=(50, 10)).astype(np.float32)
    model, history = train_autoencoder(normal, hidden=16, bottleneck=2, epochs=30, batch=256, patience=5)
    err_normal = reconstruction_error(model, normal[:500])
    err_anomaly = reconstruction_error(model, anomalies)
    assert np.median(err_anomaly) > 3 * np.median(err_normal)
    assert len(history) >= 1 and reconstruction_error(model, normal[:7], per_feature=True).shape == (7, 10)
