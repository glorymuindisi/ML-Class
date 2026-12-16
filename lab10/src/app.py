import time
from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel
from lab10.src.run_lab10 import (
    load_lab8_model_and_baseline,
    log_prediction,
    predict_probs,
    validate_input_tensor,
)

app = FastAPI(title="Lab 10 Inference API")
MODEL, LAB8_ACC, _, _ = load_lab8_model_and_baseline(synthetic=False)


class PredictPayload(BaseModel):
  image: list


@app.get("/health")
def health() -> dict:
  return {
      "status": "ok",
      "model_loaded": MODEL is not None,
      "lab8_accuracy": LAB8_ACC,
  }


@app.post("/predict")
def predict(payload: PredictPayload) -> dict:
  try:
    arr = validate_input_tensor(np.asarray(payload.image, dtype=np.float32))
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc

  t0 = time.perf_counter_ns()
  probs = predict_probs(MODEL, arr)[0]
  latency_ms = (time.perf_counter_ns() - t0) * 1e-6
  record = log_prediction(arr[0], probs, latency_ms)
  return {
      "prediction": record["prediction"],
      "confidence": record["confidence"],
      "probabilities": [float(x) for x in probs],
      "latency_ms": record["latency_ms"],
  }