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
"""
Run the existing pipeline on LOCAL slide files instead of PMA.

Nothing in run.py or src/ is changed. This script swaps the four
pma_python.core functions the pipeline calls (connect, get_slide_info,
get_pixel_dimensions, get_region) for local OpenSlide versions, then runs
run.py exactly as it is.

Usage (from the repo folder):
    python run_local.py --csv test.csv --models cnn-seg --out out_local

The CSV's `slide_ref` column holds LOCAL .svs paths, e.g.
    slide_ref
    tcga_slides/TCGA-BA-4074-01Z-00-DX1.937DC1B1-C9A4-4E67-B5FD-A0C0C60D2628.svs
"""
import os
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"   # same as run.py: before NumPy loads

import math
import runpy
import sys

import openslide
from PIL import Image, ImageCms
from pma_python import core

APPLY_ICC = True   # apply the slide's embedded ICC profile (-> sRGB) when it has one

_slides = {}
_icc = {}


def _icc_transform(path):
    """Built once per process and slide. None if the slide has no profile."""
    key = (os.getpid(), path)
    if key not in _icc:
        profile = _open(path).color_profile
        _icc[key] = None if profile is None else ImageCms.buildTransform(
            profile, ImageCms.createProfile("sRGB"), "RGB", "RGB",
            renderingIntent=ImageCms.getDefaultIntent(profile))
    return _icc[key]


def _open(path):
    """One OpenSlide handle per process (DataLoader workers each open their own)."""
    key = (os.getpid(), path)
    if key not in _slides:
        _slides[key] = openslide.OpenSlide(path)
    return _slides[key]


def local_connect(*args, **kwargs):
    return "local"


def local_get_slide_info(slideRef, sessionID=None, **kwargs):
    s = _open(slideRef)
    w, h = s.dimensions
    return {
        "Width": w,
        "Height": h,
        "MicrometresPerPixelX": float(s.properties[openslide.PROPERTY_NAME_MPP_X]),
        "MicrometresPerPixelY": float(s.properties[openslide.PROPERTY_NAME_MPP_Y]),
    }


def local_get_pixel_dimensions(slideRef, sessionID=None, **kwargs):
    return _open(slideRef).dimensions


def local_get_region(slideRef, x=0, y=0, width=0, height=0, scale=1,
                     sessionID=None, **kwargs):
    """Same inputs as PMA: (x, y, width, height) in level-0 pixels, output
    shrunk by `scale`. Reads from the most detailed pyramid level that is not
    coarser than needed, then bilinear-resizes (PIL BILINEAR) to round(width*scale) x
    round(height*scale). ICC applied before resizing if APPLY_ICC and the
    slide has a profile. Transparent areas become white."""
    s = _open(slideRef)
    x, y, width, height = int(round(x)), int(round(y)), int(round(width)), int(round(height))
    out_w = max(1, round(width * scale))
    out_h = max(1, round(height * scale))

    level = s.get_best_level_for_downsample(1 / scale)
    ds = s.level_downsamples[level]
    read_w = max(1, math.ceil(width / ds))
    read_h = max(1, math.ceil(height / ds))

    rgba = s.read_region((x, y), level, (read_w, read_h))
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, mask=rgba.split()[3])
    del rgba

    if APPLY_ICC:
        transform = _icc_transform(slideRef)
        if transform is not None:
            img = ImageCms.applyTransform(img, transform)

    if img.size != (out_w, out_h):
        img = img.resize((out_w, out_h), Image.BILINEAR, box=(0, 0, width / ds, height / ds))
    return img


core.connect = local_connect
core.get_slide_info = local_get_slide_info
core.get_pixel_dimensions = local_get_pixel_dimensions
core.get_region = local_get_region

sys.argv[0] = "run.py"
runpy.run_path("run.py", run_name="__main__")