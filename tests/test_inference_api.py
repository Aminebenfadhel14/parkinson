"""Integration checks against the local checkpoints and cohort (no external data)."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import torch

import src.inference_service as inference
from run_frontend import RangeHTTPRequestHandler
from train_fusion_models import build_trajectories, extract_labeled_sequences


@unittest.skipUnless((inference.ROOT / "data/processed/test_tabular_latest.parquet").is_file(), "Requires the authorized local processed cohort")
class InferenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = inference.InferenceService()
        inference._service = cls.service
        cls.patno = cls.service.patients()[0]["patno"]
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHTTPRequestHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, path, body=None):
        request = urllib.request.Request(self.base + path)
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, json.loads(response.read())

    def test_all_selectable_models_execute_finite_real_predictions(self):
        for key in inference.MODEL_NAMES:
            with self.subTest(model=key):
                result = self.service.predict(self.patno, key)
                self.assertEqual(result["model"], key)
                self.assertEqual(result["source"], "local_trained_checkpoint")
                self.assertTrue(np.isfinite(list(result["predictions"].values())).all())
                json.dumps(result, allow_nan=False)

    def test_fusion_matches_original_training_extractor(self):
        # Use the original training helpers as the independent contract oracle.
        history = self.service.history(self.patno)
        scaled = build_trajectories(history, inference.ALL_FEATURE_COLS, self.service.scaler, self.service.medians)
        latest = self.service.tabular.loc[[self.patno]].reset_index(drop=True)
        sequences, anchors, *_ = extract_labeled_sequences(scaled, inference.ALL_FEATURE_COLS, mode="latest_only", latest_pats_df=latest)
        values = torch.tensor(sequences[0], dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            expected = self.service.models["late_fusion.pt"](
                values, torch.ones(values.shape[:2], dtype=torch.bool),
                torch.tensor([values.shape[1]]), torch.tensor(anchors, dtype=torch.float32),
            )
        actual = self.service.predict(self.patno, "late_fusion.pt")
        self.assertAlmostEqual(actual["predictions"]["12"], expected[0].item(), places=5)
        self.assertAlmostEqual(actual["predictions"]["24"], expected[1].item(), places=5)

    def test_future_patient_visits_do_not_change_predictions(self):
        before = self.service.predict(self.patno)
        original = self.service.longitudinal
        future = self.service.history(self.patno).iloc[[-1]].copy()
        future["visit_date"] = pd.to_datetime(future.visit_date) + pd.DateOffset(years=20)
        future["NP3TOT"] = 132.0
        try:
            self.service.longitudinal = pd.concat([original, future], ignore_index=True)
            after = self.service.predict(self.patno)
            self.assertEqual(before["input_visits"], after["input_visits"])
            self.assertEqual(before["predictions"], after["predictions"])
        finally:
            self.service.longitudinal = original

    def test_api_catalog_and_prediction(self):
        status, _, health = self.request("/api/health")
        self.assertEqual(status, 200)
        self.assertFalse(health["streamlit"])
        status, _, data = self.request("/api/patients")
        self.assertEqual(status, 200)
        self.assertEqual(data["count"], 583)
        status, _, catalog = self.request("/api/models")
        self.assertEqual(len(catalog["models"]), 7)
        status, headers, result = self.request("/api/predict", {"patno": self.patno, "model": "auto"})
        self.assertEqual(status, 200)
        self.assertEqual(result["patno"], self.patno)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def test_invalid_requests_never_fall_back_to_demo_predictions(self):
        for body, expected in [
            ({"patno": 999999999}, 404),
            ({"patno": self.patno, "model": "../../unknown.pt"}, 400),
            ({"patno": self.patno, "scenario": "trial"}, 400),
            ({"patno": True}, 400),
            ({"patno": 3.5}, 400),
            ({}, 400),
            ([], 400),
        ]:
            with self.subTest(body=body):
                status, _, result = self.request("/api/predict", body)
                self.assertEqual(status, expected)
                self.assertIn("error", result)
                self.assertNotIn("predictions", result)


if __name__ == "__main__":
    unittest.main()
