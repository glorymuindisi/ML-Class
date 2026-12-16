from locust import HttpUser, between, task
import numpy as np


class Lab10User(HttpUser):
  wait_time = between(0.01, 0.05)

  def on_start(self):
    self.body = {
        "image": np.random.rand(28, 28).astype(np.float32).tolist()
    }

  @task
  def call_predict(self):
    self.client.post("/predict", json=self.body)