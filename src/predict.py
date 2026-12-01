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
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def _compute_patch_weight(x, y, height, width, patch_size, overlap_absolute):
    """Standalone replacement for WSIDataset._compute_initial_patch_weight —
    no `self` needed, just the geometry it actually used."""
    PS = patch_size
    l = overlap_absolute

    if l == 0:
        return np.ones((PS, PS), dtype=np.float32)

    a = np.arange(l) + 1
    a = 1 - (a / (1 + l))

    wl = np.ones((PS, PS))
    wr = np.ones((PS, PS))
    wt = np.ones((PS, PS))
    wb = np.ones((PS, PS))

    if x + PS < width:
        wr[:, PS - l:] = a
    if x > 0:
        wl[:, :l] = a[::-1]
    if y > 0:
        wt[:l, :] = a[::-1][:, None]
    if y + PS < height:
        wb[PS - l:, :] = a[:, None]

    return wr * wl * wt * wb



class _TileFetcher(Dataset):
    """One __getitem__ = one fetch of one fixed-size grid tile, sliced into
    the patches whose origin falls in that tile cell. No fetch margin:
    requires tile % patch_size == 0. Note this does NOT guarantee every
    patch stays inside its tile — _axis_starts clamps the last row/column
    to end flush with the slide edge, and that clamped position is not
    tile-aligned. A slide whose width/height isn't itself a multiple of
    patch_size can still produce an edge patch that gets truncated here.
    """

    def __init__(self, dataset, slide_ref, info, patch_size, tile=4096):
        if tile < patch_size:
            raise ValueError(f"tile ({tile}) must be >= patch_size ({patch_size}).")
        if tile % patch_size != 0:
            raise ValueError(
                f"tile ({tile}) must be a multiple of patch_size ({patch_size})."
            )

        self.dataset = dataset
        self.slide_ref = slide_ref
        self.info = info
        self.patch_size = patch_size
        self.tile = tile

        W, H = info["scaled_width"], info["scaled_height"]

        pcs = info["patch_coordinates"]
        buckets = {}
        for x0, y0 in pcs:
            key = (int(x0) // tile, int(y0) // tile)
            buckets.setdefault(key, []).append((int(x0), int(y0)))

        self.tiles = []
        for (tix, tiy), coords in buckets.items():
            tx0, ty0 = tix * tile, tiy * tile
            fetch_w = min(tile + patch_size, W - tx0)
            fetch_h = min(tile + patch_size, H - ty0)
            self.tiles.append((tx0, ty0, fetch_w, fetch_h, np.asarray(coords, dtype=np.int64)))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        tx0, ty0, fetch_w, fetch_h, coords = self.tiles[idx]
        info = self.info
        dx, dy = info["downsample_x"], info["downsample_y"]
        ps = self.patch_size

        tile_img = np.asarray(self.dataset._read_region(
            self.slide_ref,
            x=round(tx0 * dx), y=round(ty0 * dy),
            width=round(fetch_w * dx), height=round(fetch_h * dy),
            scale=1 / dx,
        ))[:fetch_h, :fetch_w]

        patches = np.stack([
            tile_img[y - ty0:y - ty0 + ps, x - tx0:x - tx0 + ps]
            for x, y in coords
        ])
        return patches, coords


def select_tile_size(patch_size, lo=4000, hi=4500):
    if 4096 % patch_size == 0:
        return 4096
    if 4032 % patch_size == 0:
        return 4032
    tile = -(-lo // patch_size) * patch_size   # round lo up to a multiple
    if tile > hi:
        raise ValueError(
            f"No multiple of patch_size={patch_size} between {lo} and {hi}"
        )
    return tile



def predict_slide(
    dataset,
    model,
    slide_ref,
    normalise,
    device,
    batch_size=16,
    num_workers=8,
    tile=None,
    argmax=True,
    confidence = None,
    on_batch=None
):
    """Standalone version of the old WSIDataset.predict_slide. `dataset`
    is any WSIDataset instance — used only for ._read_region and its
    per-slide `info` dicts, both public-ish/read-only accesses."""
    model.eval()

    info = next(
        (info for info in dataset.slide_infos if info["slide_ref"] == slide_ref),
        None,
    )
    if info is None:
        raise ValueError(f"{slide_ref!r} is not part of this dataset.")
    if confidence is not None and argmax:
        raise ValueError("Both confidence and argmax can not be true.")

    H, W = info["scaled_height"], info["scaled_width"]
    PS = dataset.patch_size
    overlap_absolute = dataset.overlap_absolute

    if tile is None:
        tile = select_tile_size(PS)
    
    dummy = torch.zeros(1, 3, PS, PS, device=device)
    with torch.no_grad():
        num_classes = model(dummy).shape[1]

    prediction = np.zeros((num_classes, H, W), dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)

    if normalise is not None:
        mean, std = normalise
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    tile_dataset = _TileFetcher(dataset, slide_ref, info, patch_size=PS, tile=tile)
    loader = DataLoader(
        tile_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda b: b[0],
    )

    for patches, coords in tqdm(loader, total=len(tile_dataset), desc=f"Predicting {slide_ref}"):
        if len(coords) == 0:
            continue

        for start in range(0, len(coords), batch_size):
            batch_patches = patches[start:start + batch_size]
            batch_coords = coords[start:start + batch_size]

            images = torch.from_numpy(batch_patches).to(device)
            images = images.permute(0, 3, 1, 2).float().div_(255.0)
            if normalise is not None:
                images = (images - mean_t) / std_t

            with torch.no_grad():
                probs = torch.softmax(model(images), dim=1).cpu().numpy()
            if on_batch is not None:                 # OOD: pass this batch's patch coordinates on
                on_batch(batch_coords)

            for prob, (x, y) in zip(probs, batch_coords):
                x, y = int(x), int(y)
                weight = _compute_patch_weight(x, y, H, W, PS, overlap_absolute)
                prediction[:, y:y + PS, x:x + PS] += prob * weight[None]
                weight_sum[y:y + PS, x:x + PS] += weight

    covered = weight_sum > 0
    np.divide(prediction, weight_sum[None], out=prediction, where=covered[None])
    del weight_sum

    if argmax:
        return prediction.argmax(axis=0).astype(np.uint8)
    elif confidence is not None:
        tumor_prob = prediction[2]
        other = prediction[[0, 1]].argmax(axis=0)
        other_prob = prediction[[0, 1]].max(axis=0)
        return np.where(tumor_prob - other_prob >= confidence, 2, other).astype(np.uint8)
    return prediction
