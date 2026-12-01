"""OOD check (PMA): compare our OOD patch scores with the reference scores.

reference_pma/ood/<model>.csv holds 100 random patches per TCGA test slide with the
original OOD score (columns slide, x, y, score). Each patch is read with one PMA call,
the same way the original feature extraction read it, scored with src/ood.py, and
compared with the reference score.

    python test_ood.py --models cnn-seg uni2h-seg vitl-seg
"""
import os
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"   # must run before NumPy is imported anywhere

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import urllib3
import yaml
from dotenv import load_dotenv
from pma_python import core

from src.slide_grid import SlideGrid
from src.load_model import load_model
from src.ood import OODScorer

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--models", required=True, nargs="+", choices=["cnn-seg", "uni2h-seg", "vitl-seg"],
                    help="which model(s) to check")
parser.add_argument("--ref_dir", default="reference_pma/ood",
                    help="folder with the reference CSVs (<model>.csv)")
parser.add_argument("--batch_size", type=int, default=32,
                    help="patches per forward pass")
parser.add_argument("--max_rel_diff_pct", type=float, default=2.0,
                    help="a patch passes if |new - reference| / |reference| * 100 <= this")
parser.add_argument("--report", default=None,
                    help="optional CSV path for the per-patch results")
args = parser.parse_args()


IMAGENET_STATS = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]

# model key -> (experiment name in configs/experiments.yaml, weight file); same as run.py
MODELS = {
    "cnn-seg": ("exp12e_pharynx2", "model_checkpoints/cnn-seg.pt"),
    "uni2h-seg": ("uni_2_fixed01_pharynx2", "model_checkpoints/uni2h-seg.pt"),
    "vitl-seg": ("vit_l_pharynx2", "model_checkpoints/vitl-seg.pt"),
}

NUM_WORKERS = int(os.getenv("NUM_WORKERS") or 4)   # parallel PMA reads; 4 if not set or empty in .env

session_id = core.connect(
    pmacoreURL=os.getenv("PMA_URL"),
    pmacoreUsername=os.getenv("PMA_USERNAME"),
    pmacorePassword=os.getenv("PMA_PASSWORD"),
    verify=False
)

with open("configs/experiments.yaml", "r") as f:
    experiments = yaml.safe_load(f)["experiments"]

if any(m in args.models for m in ("uni2h-seg", "vitl-seg")) and not torch.cuda.is_available():
    raise SystemExit("No GPU visible. uni2h-seg and vitl-seg need an NVIDIA GPU "
                     "(with Docker, run with --gpus all).")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

mean_t = torch.as_tensor(IMAGENET_STATS[0], dtype=torch.float32, device=device).view(1, 3, 1, 1)
std_t = torch.as_tensor(IMAGENET_STATS[1], dtype=torch.float32, device=device).view(1, 3, 1, 1)

all_rows = []
model_pass = {}

for model_key in args.models:
    exp_name, weight_path = MODELS[model_key]
    config = experiments[exp_name]
    PS = config["patch_size"]

    model = load_model(config, weight_path, device)
    model.to(device)
    model.eval()
    ood = OODScorer(model, config["model_name"], os.path.join("model_checkpoints", "ood", model_key))

    ref = pd.read_csv(os.path.join(args.ref_dir, f"{model_key}.csv"))
    print(f"\n[{model_key}] {len(ref)} patches on {ref['slide'].nunique()} slides | "
          f"pass if relative diff <= {args.max_rel_diff_pct}%")

    n_fail_model = 0
    for slide_ref, rows in ref.groupby("slide", sort=False):
        dataset = SlideGrid([slide_ref], config["target_mpp"], PS, config["background_threshold_scale"],
                            session_id=session_id, verbose=False, overlap=0.0,
                            image_format=config["image_format"])
        info = dataset.slide_infos[0]
        dx, dy = info["downsample_x"], info["downsample_y"]

        coords = rows[["x", "y"]].to_numpy(dtype=np.int64)

        # one PMA read per patch, same arguments as WSIDataset._read_patch_image
        def read_patch(xy):
            x, y = int(xy[0]), int(xy[1])
            img = np.asarray(dataset._read_region(
                slide_ref,
                x=round(x * dx), y=round(y * dy),
                width=round(PS * dx), height=round(PS * dy),
                scale=1 / dx,
            ))
            if img.shape != (PS, PS, 3):
                raise ValueError(f"{slide_ref} ({x}, {y}): patch shape {img.shape}, expected {(PS, PS, 3)}")
            return img

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            patches = np.stack(list(pool.map(read_patch, coords)))     # map keeps the reference order

        ood.reset()
        for start in range(0, len(patches), args.batch_size):
            images = torch.from_numpy(patches[start:start + args.batch_size]).to(device)
            images = images.permute(0, 3, 1, 2).float().div_(255.0)
            images = (images - mean_t) / std_t
            with torch.no_grad():
                model(images)
            ood.on_batch(coords[start:start + args.batch_size])

        res = ood.slide_result()
        if not np.array_equal(np.asarray(res["ood_patch_xy"]), coords):
            raise ValueError(f"{slide_ref}: scored patch coordinates differ from the reference order")

        new = np.asarray(res["ood_patch_score"], dtype=np.float64)
        old = rows["score"].to_numpy(dtype=np.float64)
        abs_diff = np.abs(new - old)
        rel_pct = abs_diff / np.abs(old) * 100
        fail = rel_pct > args.max_rel_diff_pct
        n_fail_model += int(fail.sum())

        print(f"  {os.path.basename(slide_ref)} | n {len(rows)} | "
              f"max |diff| {abs_diff.max():.4f} | mean |diff| {abs_diff.mean():.4f} | "
              f"max rel {rel_pct.max():.4f}% | mean rel {rel_pct.mean():.4f}% | fail {int(fail.sum())}")

        all_rows.append(pd.DataFrame({
            "model": model_key, "slide": slide_ref, "x": coords[:, 0], "y": coords[:, 1],
            "reference_score": old, "new_score": new, "abs_diff": abs_diff,
            "rel_diff_pct": rel_pct, "pass": ~fail,
        }))

    model_pass[model_key] = n_fail_model == 0
    print(f"[{model_key}] {'PASS' if n_fail_model == 0 else 'FAIL'} | {n_fail_model} / {len(ref)} patches over the limit")

    del model, ood
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if args.report:
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    pd.concat(all_rows, ignore_index=True).to_csv(args.report, index=False)
    print(f"\nsaved {args.report}")

print("\nSUMMARY")
for m, ok in model_pass.items():
    print(f"  {m}: {'PASS' if ok else 'FAIL'}")

sys.exit(0 if all(model_pass.values()) else 1)