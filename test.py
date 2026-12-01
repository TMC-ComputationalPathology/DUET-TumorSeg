"""Compare new eval-pipeline masks with the old pipeline's cached pred_masks.

Reads only. For every slide in the CSV it finds:
  new: <new_dir>/<slide name>.npz
  old: <old_dir>/<slide name>.npz                                   (local references), else
       <old_dir>/<slide basename with '.' -> '_'>_ov0.25_*.npz   (PMA references, old cache naming)
and reports identical-pixel %, number of differing pixels and tumor Dice.
"""
import os
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"   # must run before NumPy is imported anywhere
import argparse
import glob
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True, help="CSV with the slide paths (PMA or local)")
parser.add_argument("--column", default="slide_ref", help="CSV column with the slide paths")
parser.add_argument("--new_dir", required=True, help="new pipeline masks folder, e.g. out/cnn-seg/masks")
parser.add_argument("--old_dir", required=True, help="old pipeline cache_dir")
parser.add_argument("--report", default="parity_report.csv", help="where to save the per-slide report")
parser.add_argument("--min_identical_pct", type=float, default=99.0,
                    help="identical-pixel %% at or above which a slide can count as matching")
parser.add_argument("--min_tumor_dice", type=float, default=0.99,
                    help="tumor Dice must be above this for a slide to count as matching")
args = parser.parse_args()

slide_refs = pd.read_csv(args.csv)[args.column].to_list()

rows = []
for slide_ref in slide_refs:
    base = os.path.basename(slide_ref)
    name = os.path.splitext(base)[0]
    safe = base.replace(".", "_")

    row = {"slide_ref": slide_ref, "status": "", "differing_pixels": np.nan,
           "identical_pct": np.nan, "tumor_dice": np.nan,
           "tumor_px_old": np.nan, "tumor_px_new": np.nan}

    new_path = os.path.join(args.new_dir, name + ".npz")
    old_plain = os.path.join(args.old_dir, name + ".npz")                    # local references
    old_matches = ([old_plain] if os.path.exists(old_plain)
                   else glob.glob(os.path.join(args.old_dir, f"{safe}_ov0.25_*.npz")))   # PMA references (old cache naming)

    if not os.path.exists(new_path):
        row["status"] = "missing_new"
        rows.append(row)
        continue
    if len(old_matches) == 0:
        row["status"] = "missing_old"
        rows.append(row)
        continue
    if len(old_matches) > 1:
        row["status"] = f"multiple_old({len(old_matches)})"
        rows.append(row)
        continue

    new = np.load(new_path)["pred_mask"]
    old = np.load(old_matches[0])["pred_mask"]

    if new.shape != old.shape:
        row["status"] = f"shape_mismatch old{old.shape} new{new.shape}"
        rows.append(row)
        continue

    differ = int((new != old).sum())
    t_old, t_new = old == 2, new == 2
    inter = int((t_old & t_new).sum())
    denom = int(t_old.sum() + t_new.sum())

    identical_pct = 100 * (1 - differ / new.size)
    dice = 2 * inter / denom if denom > 0 else None          # None = no tumor in either mask
    dice_ok = dice is None or dice > args.min_tumor_dice
    if differ == 0:
        row["status"] = "identical"
    elif identical_pct >= args.min_identical_pct and dice_ok:
        row["status"] = "match"
    else:
        row["status"] = "differs"
    row["differing_pixels"] = differ
    row["identical_pct"] = round(identical_pct, 6)
    row["tumor_dice"] = round(2 * inter / denom, 6) if denom > 0 else np.nan   # nan = no tumor in either
    row["tumor_px_old"] = int(t_old.sum())
    row["tumor_px_new"] = int(t_new.sum())
    rows.append(row)

    print(f"{row['status']:>10} | identical {row['identical_pct']:.4f}% | differ {differ:>10} | dice {row['tumor_dice']} | {name}")

report = pd.DataFrame(rows)
report.to_csv(args.report, index=False)

print("\n===== SUMMARY =====")
print(f"slides in CSV: {len(slide_refs)}")
print(report["status"].value_counts().to_string())
not_ok = report[~report["status"].isin(["identical", "match"])]
if len(not_ok):
    print("\nNot matching:")
    print(not_ok[["slide_ref", "status", "identical_pct", "differing_pixels", "tumor_dice"]].to_string(index=False))
print(f"\nreport saved: {args.report}")