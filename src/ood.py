# Copyright 2026 Harshit Kalra, TIFR
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# 
"""Optional OOD scoring (run.py --ood).
Per patch: feature caught during prediction -> L2 -> PCA -> GMM score, scored batch by batch.
prep() and the score formula are copied from ood_score.py; the features follow the feature-extraction script:
  ResNet: stage4 output -> global average pool | adapter models: encoder CLS token."""
import json
import os

import joblib
import numpy as np


def prep(X, l2):                                  # copied unchanged from ood_score.py
    X = X.astype(np.float32)
    if l2:
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


class OODScorer:
    def __init__(self, model, model_name, ood_dir):
        pca_file = joblib.load(os.path.join(ood_dir, "pca.joblib"))
        self.pca, self.l2 = pca_file["pca"], pca_file["l2"]
        self.gmm = joblib.load(os.path.join(ood_dir, "gmm_K8.joblib"))["gmm"]
        with open(os.path.join(ood_dir, "thresholds.json")) as f:
            self.thr = json.load(f)
        self.patch_p95 = self.thr["patch_p95"]
        self._last = None
        if model_name in ("resnet34_unet", "resnet50_unet"):
            model.stage4.register_forward_hook(self._hook_resnet)
        else:
            model.encoder.register_forward_hook(self._hook_adapter)
        self.reset()

    def _hook_resnet(self, module, inputs, output):      # stage4 output -> global average pool
        self._last = output.mean(dim=(2, 3))

    def _hook_adapter(self, module, inputs, output):     # encoder returns (CLS token, [f1, f2, f3, f4]) -> CLS
        self._last = output[0]

    def slide_level(self, value, key):                    # key: "wsi_mean" or "wsi_frac"; verdict vs train slides
        if np.isnan(value):
            return "n/a"
        if value > self.thr[f"{key}_p99"]:
            return "above train p99"
        if value > self.thr[f"{key}_p95"]:
            return "above train p95"
        return "within train p95"

    def reset(self):                                      # call before each slide
        self.scores, self.xy = [], []

    def on_batch(self, batch_coords):                     # called by predict_slide after each batch's forward pass
        X = self._last.float().cpu().numpy()
        self.scores.append(-self.gmm.score_samples(self.pca.transform(prep(X, self.l2))))   # as ood_score.py
        self.xy.append(np.asarray(batch_coords, dtype=np.int64))

    def slide_result(self):
        if not self.scores:                               # slide with no patches
            return {"ood_patch_xy": np.zeros((0, 2), dtype=np.int64), "ood_patch_score": np.zeros(0),
                    "ood_wsi_mean": np.float64(np.nan), "ood_wsi_frac": np.float64(np.nan)}
        score = np.concatenate(self.scores)
        return {"ood_patch_xy": np.concatenate(self.xy),
                "ood_patch_score": score,
                "ood_wsi_mean": np.float64(score.mean()),
                "ood_wsi_frac": np.float64((score > self.patch_p95).mean())}   # as patch_ood_percentile