"""Download the TCGA test slides listed in TCGA_slides_uuid.csv from the GDC and verify each one.

For every row (Slide, UUID): ask the GDC for the file's official md5 and size, skip the slide if a
correct copy is already in the output folder, otherwise download it and check md5 + size.

Usage: python download_tcga.py [--csv TCGA_slides_uuid.csv] [--out tcga_slides]
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request

GDC = "https://api.gdc.cancer.gov"
CHUNK = 1 << 20
TRIES = 3


def gdc_meta(uuid):
    with urllib.request.urlopen(f"{GDC}/files/{uuid}?fields=md5sum,file_size,file_name") as r:
        return json.load(r)["data"]


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def is_ok(path, meta):
    return (os.path.exists(path) and os.path.getsize(path) == meta["file_size"]
            and md5_of(path) == meta["md5sum"])


def download(uuid, dst):
    part = dst + ".part"
    with urllib.request.urlopen(f"{GDC}/data/{uuid}") as r, open(part, "wb") as f:
        for b in iter(lambda: r.read(CHUNK), b""):
            f.write(b)
    os.replace(part, dst)                         # only a complete download gets the real name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="TCGA_slides_uuid.csv", help="CSV with columns Slide, UUID")
    ap.add_argument("--out", default="tcga_slides", help="folder the slides are saved in")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} slides in {args.csv}")

    failed = []
    for i, row in enumerate(rows, 1):
        name, uuid = row["Slide"].strip(), row["UUID"].strip()
        dst = os.path.join(args.out, name)
        meta = gdc_meta(uuid)
        if meta["file_name"] != name:
            print(f"[{i}/{len(rows)}] WARNING: GDC file name is {meta['file_name']}, CSV says {name}")
        if is_ok(dst, meta):
            print(f"[{i}/{len(rows)}] OK, already present: {name}")
            continue
        for t in range(1, TRIES + 1):
            print(f"[{i}/{len(rows)}] downloading {name} ({meta['file_size'] / 1e6:.0f} MB, try {t}/{TRIES})")
            try:
                download(uuid, dst)
            except Exception as e:
                print(f"    download error: {e}")
            if is_ok(dst, meta):
                print("    OK, md5 and size verified")
                break
        else:
            print(f"    FAILED after {TRIES} tries")
            failed.append(name)
            if os.path.exists(dst + ".part"):
                os.remove(dst + ".part")

    print(f"\n{len(rows) - len(failed)}/{len(rows)} slides verified in {args.out}/")
    if failed:
        print("failed:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()