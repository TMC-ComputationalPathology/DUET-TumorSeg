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

import os
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"   # must run before NumPy is imported anywhere

import argparse

import numpy as np
import pandas as pd
import torch
import urllib3
import yaml
from dotenv import load_dotenv
from pma_python import core

from src.slide_grid import SlideGrid
from src.predict import predict_slide
from src.overlay import render_mask_overlay
from src.load_model import load_model
from src.ood import OODScorer

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True,
                    help="CSV with one slide path per row (PMA path for run.py, local file path for run_local.py)")
parser.add_argument("--column", default="slide_ref",
                    help="name of the CSV column holding the slide paths")
parser.add_argument("--models", required=True, nargs="+", choices=["cnn-seg", "uni2h-seg", "vitl-seg"],
                    help="which final model(s) to run")
parser.add_argument("--out", default="out",
                    help="output folder")
parser.add_argument("--batch_size", type=int, default=32,
                    help="patches per forward pass (default 32, the validated setting)")
parser.add_argument("--ood", action="store_true",
                    help="also save per-patch OOD scores and slide OOD scores in each mask .npz")
args = parser.parse_args()


IMAGENET_STATS = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]

# model key -> (experiment name in configs/experiments.yaml, weight file)
MODELS = {
    "cnn-seg": ("exp12e_pharynx2", "model_checkpoints/cnn-seg.pt"),
    "uni2h-seg": ("uni_2_fixed01_pharynx2", "model_checkpoints/uni2h-seg.pt"),
    "vitl-seg": ("vit_l_pharynx2", "model_checkpoints/vitl-seg.pt"),
}

# Fixed prediction settings, as in the original eval script
OVERLAP = 0.25
BATCH_SIZE = args.batch_size
NUM_WORKERS = int(os.getenv("NUM_WORKERS") or 4)
OVERLAY_DOWNSAMPLE = 64

pmacoreURL = os.getenv("PMA_URL")
pmacoreUsername = os.getenv("PMA_USERNAME")
pmacorePassword = os.getenv("PMA_PASSWORD")

session_id = core.connect(
    pmacoreURL=pmacoreURL,
    pmacoreUsername=pmacoreUsername,
    pmacorePassword=pmacorePassword,
    verify = False
)

print(session_id)

with open("configs/experiments.yaml", "r") as f:
    experiments = yaml.safe_load(f)["experiments"]

slide_refs = pd.read_csv(args.csv)[args.column].to_list()

if ("uni2h-seg" in args.models or "vitl-seg" in args.models) and not torch.cuda.is_available():
    raise SystemExit("No GPU visible. The uni2h-seg and vitl-seg models need an NVIDIA GPU "
                     "(with Docker, run with --gpus all).")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)

mean, std = IMAGENET_STATS

for model_key in args.models:
    exp_name, weight_path = MODELS[model_key]
    config = experiments[exp_name]

    target_mpp = config["target_mpp"]
    patch_size = config["patch_size"]
    background_threshold_scale = config["background_threshold_scale"]
    image_format = config["image_format"]

    model = load_model(config, weight_path, device)
    model.to(device)
    ood = OODScorer(model, config["model_name"], os.path.join("model_checkpoints", "ood", model_key)) if args.ood else None

    mask_dir = os.path.join(args.out, model_key, "masks")
    overlay_dir = os.path.join(args.out, model_key, "overlays")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    for i, slide_ref in enumerate(slide_refs, start=1):
        print(f"[{model_key}] slide {i}/{len(slide_refs)}: {slide_ref}")
        try:
            dataset = SlideGrid([slide_ref], target_mpp, patch_size, background_threshold_scale,
                                session_id=session_id, verbose=False, overlap=OVERLAP,
                                image_format=image_format)

            if ood is not None:
                ood.reset()
            pred_mask = predict_slide(dataset, model, slide_ref, (mean, std),
                                      device, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                                      argmax=True, confidence=None,
                                      on_batch=ood.on_batch if ood is not None else None)

            name = os.path.splitext(os.path.basename(slide_ref))[0]

            mask_path = os.path.join(mask_dir, name + ".npz")
            ood_res = ood.slide_result() if ood is not None else {}
            np.savez_compressed(mask_path, pred_mask=pred_mask, **ood_res)
            print("saved mask:", mask_path)
            if ood_res:
                print(f"OOD: wsi mean {ood.slide_level(ood_res['ood_wsi_mean'], 'wsi_mean')} | "
                      f"wsi frac {ood.slide_level(ood_res['ood_wsi_frac'], 'wsi_frac')} | "
                      f"{len(ood_res['ood_patch_score'])} patches")

            overlay = render_mask_overlay(dataset, slide_ref, pred_mask,
                                          downsample=OVERLAY_DOWNSAMPLE, show=False)
            overlay_path = os.path.join(overlay_dir, name + ".png")
            overlay.save(overlay_path)
            print("saved overlay:", overlay_path)
        except Exception as e:
            print("Skipping slide :", slide_ref, "| Error:", e)