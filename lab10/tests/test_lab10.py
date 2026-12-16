from fastapi.testclient import TestClient
import numpy as np
import pytest
from lab10.src.app import app
from lab10.src.run_lab10 import (
    load_lab8_model_and_baseline,
    predict_probs,
    validate_input_tensor,
)

client = TestClient(app)


def test_preprocessing_valid_and_invalid():
  valid = np.full((28, 28), 0.5, dtype=np.float32)
  assert validate_input_tensor(valid).shape == (1, 28, 28)

  for bad in [
      np.zeros((28, 28), dtype=np.float64),
      np.zeros((8, 8), dtype=np.float32),
      np.full((28, 28), 1.2, dtype=np.float32),
      np.full((28, 28), -0.1, dtype=np.float32),
  ]:
    with pytest.raises(ValueError):
      validate_input_tensor(bad)


def test_api_health_predict_and_400():
  assert client.get("/health").status_code == 200

  ok_img = np.random.rand(28, 28).astype(np.float32).tolist()
  res = client.post("/predict", json={"image": ok_img})
  assert res.status_code == 200
  assert len(res.json()["probabilities"]) == 10

  bad_res = client.post("/predict", json={"image": [[0.2, 0.3], [0.4, 0.5]]})
  assert bad_res.status_code == 400


def test_regression_1000():
  model, lab8_acc, x_1000, y_1000 = load_lab8_model_and_baseline(synthetic=False)
  x_raw = x_1000.squeeze(1).numpy().astype(np.float32)
  lo, hi = float(x_raw.min()), float(x_raw.max())
  x_01 = (
      np.clip((x_raw - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
      if hi > lo
      else np.clip(x_raw, 0.0, 1.0).astype(np.float32)
  )
  probs = predict_probs(model, validate_input_tensor(x_01))
  acc = float((probs.argmax(axis=1) == y_1000.numpy()).mean())
  threshold = lab8_acc - 0.02
  assert acc >= threshold, f"acc={acc:.4f} < threshold={threshold:.4f}"