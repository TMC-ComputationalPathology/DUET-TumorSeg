import os
import threading
import time

import numpy as np
from PIL import Image
from dotenv import load_dotenv
from pma_python import core

from src.background import TissueRegions_withfat_v2


load_dotenv()


class SlideGrid:
    """Prediction-only slice of WSIDataset: slide metadata, tissue mask,
    patch grid and the <=70% background patch filter, plus the PMA region
    reader that predict_slide and render_mask_overlay use."""

    def __init__(
        self,
        slide_refs,
        target_mpp,
        patch_size,
        background_threshold_scale,
        *,
        session_id,
        overlap=0.0,
        verbose=False,
        image_format="jpg",
    ):
        self._session_lock = threading.Lock()
        self._last_refresh = 0.0
        self._retry_count = 0

        self.target_mpp = target_mpp
        self.patch_size = patch_size
        self.background_threshold_scale = background_threshold_scale
        self._session_id = session_id
        self.image_format = image_format

        self._pma_url = os.getenv("PMA_URL")
        self._username = os.getenv("PMA_USERNAME")
        self._password = os.getenv("PMA_PASSWORD")

        if not (0.0 <= overlap < 1.0):
            raise ValueError(f"overlap must be in [0, 1); got {overlap}")
        self.overlap = overlap

        self.stride = max(1, round(self.patch_size * (1 - self.overlap)))
        self.overlap_absolute = self.patch_size-self.stride

        if self.overlap_absolute % 2:
            raise ValueError(
                f"overlap {self.overlap} at patch_size {self.patch_size} gives "
                f"overlap_absolute={self.overlap_absolute} (odd); center cropping "
                "needs an even value so margin = overlap_absolute / 2 is exact."
            )

        self.slide_infos = []
        self.slide_refs = []
        tem_slide_ref = list(slide_refs)
        if not tem_slide_ref:
            raise ValueError("slide_refs is empty; nothing to build.")

        i = 0
        total_slides = len(tem_slide_ref)

        for slide_ref in tem_slide_ref:
            if verbose and (i % 25 == 0):
                print(f"Processing slide {i+1} out of {total_slides}")
            try:
                info = self._prepare_slide(slide_ref)
            except Exception as e:
                print(f"[SKIPPED] {slide_ref}: {type(e).__name__}: {e}")
                i += 1
                continue
            self.slide_refs.append(slide_ref)
            self.slide_infos.append(info)

            i+=1
        if not self.slide_refs:
            raise ValueError("slide_refs is empty after processing")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_session_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._session_lock = threading.Lock()

    def _refresh_session(self):
        with self._session_lock:
            # if someone else refreshed in the last 5s, use theirs
            if time.time() - self._last_refresh < 5.0:
                return
            self._session_id = core.connect(self._pma_url, self._username, self._password, verify = False)
            self._last_refresh = time.time()

    # ------------------------------------------------------------------
    # Region reads
    # ------------------------------------------------------------------

    def _read_region(self, slide_ref, x, y, width, height, scale):
        for attempt in range(10):
            try:
                return core.get_region(
                    slide_ref,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    scale=scale,
                    sessionID=self._session_id,
                    format=self.image_format,
                    verify = False
                ).convert("RGB")
    
            except Exception as e:
                msg = str(e).lower()

                print(msg)
                time.sleep(1)
                self._refresh_session()
                self._retry_count += 1
        time.sleep(100)
        try:
            return core.get_region(
                    slide_ref,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    scale=scale,
                    sessionID=self._session_id,
                    format=self.image_format,
                    verify = False
                ).convert("RGB")
        except:
            raise ConnectionError(f"Failed to fetch image for {slide_ref}")

    # ------------------------------------------------------------------
    # Per-slide preprocessing (__init__ time only)
    # ------------------------------------------------------------------

    def _prepare_slide(self, slide_ref):
        session_id = self._session_id
        success = False
        count = 0
        while (not success) and (count<10):
            try:
                info = core.get_slide_info(slide_ref, sessionID=session_id)
                success = True
            except Exception as e:
                msg = str(e).lower()
                print(msg)
                if count < 9:
                    time.sleep(1)
                else:
                    time.sleep(100)
                self._refresh_session()
                session_id = self._session_id
                count+=1

        if success == False:
            raise ConnectionError("Failed to get slide info for:", slide_ref)

        width, height = info["Width"], info["Height"]
        mpp_x, mpp_y = info["MicrometresPerPixelX"], info["MicrometresPerPixelY"]
        tissue_mask = self._create_tissue_mask(slide_ref, session_id)

        # NOTEBOOK PARITY: cell 10 -- downsample factors and scaled canvas size.
        downsample_x = self.target_mpp / mpp_x
        downsample_y = self.target_mpp / mpp_y

        scaled_width = int(width / downsample_x)
        scaled_height = int(height / downsample_y)

        patch_coordinates = self._generate_patch_coordinates(scaled_width, scaled_height)
        patch_coordinates = np.asarray(patch_coordinates, dtype=np.int64)

        patch_stats = self._compute_patch_stats(patch_coordinates, tissue_mask,
                                                scaled_width, scaled_height)

        keep_mask = self._patch_filter(patch_stats)
        patch_coordinates = patch_coordinates[keep_mask]

        return {
            "slide_ref": slide_ref,
            "width": width,
            "height": height,
            "scaled_width": scaled_width,
            "scaled_height": scaled_height,
            "downsample_x": downsample_x,
            "downsample_y": downsample_y,
            "patch_coordinates": patch_coordinates,
        }

    def _create_tissue_mask(self, slide_ref, session_id):
        raw_mask = TissueRegions_withfat_v2(slide_ref, session_id,
                                            scale=1 / self.background_threshold_scale)
        tissue_mask = raw_mask / 255

        return tissue_mask

    def _generate_patch_coordinates(self, scaled_width, scaled_height):
        """Lays out a regular (x, y) patch grid over a (scaled_width,
        scaled_height) canvas, in the same row-major order as the
        notebook's plain nested loop, refined to:

          * keep the last row and last column flush with the slide's
            edge (instead of starting a tile that would run past the
            edge, or leaving an undersized tile), and
          * support `self.overlap`, an optional fractional overlap
            between adjacent tiles along both axes.

        With overlap=0 and dimensions that are exact multiples of
        patch_size, this reproduces the notebook's grid exactly.
        """

        xs = self._axis_starts(scaled_width, self.stride)
        ys = self._axis_starts(scaled_height, self.stride)

        return [(x, y) for y in ys for x in xs]

    def _axis_starts(self, length, stride):
        """Tile start positions along one axis: a regular `stride`-spaced
        grid from 0, with the final start position clamped so the last
        tile ends exactly at `length` instead of overshooting it.
        """
        patch_size = self.patch_size

        if length <= patch_size:
            return [0]

        starts = list(range(0, length - patch_size + 1, stride))

        last_start = length - patch_size
        if starts[-1] != last_start:
            starts.append(last_start)

        return starts

    def _compute_patch_stats(self, patch_coordinates, tissue_mask, scaled_width, scaled_height):
        # Put the tissue mask on the (scaled_height, scaled_width) grid,
        # ONCE -- the same grid patch_coordinates already live in.
        tissue_mask_scaled = np.array(
            Image.fromarray((tissue_mask > 0).astype(np.uint8) * 255)
            .resize((scaled_width, scaled_height), Image.NEAREST)
        ) > 0
        tissue_sat = self._integral_image(tissue_mask_scaled)
        del tissue_mask_scaled

        x0 = patch_coordinates[:, 0]
        y0 = patch_coordinates[:, 1]
        x1 = np.minimum(x0 + self.patch_size, scaled_width)
        y1 = np.minimum(y0 + self.patch_size, scaled_height)

        def box_sum(sat, x0, y0, x1, y1):
            # Grouped so every intermediate stays a valid non-negative count,
            # bounded by a single prefix sum -- no reliance on uint wraparound.
            return ((sat[y1, x1] - sat[y0, x1]) + sat[y0, x0]) - sat[y1, x0]

        tissue_sum = box_sum(tissue_sat, x0, y0, x1, y1)
        patch_area = np.maximum((x1 - x0) * (y1 - y0), 1)

        stats = np.zeros((len(patch_coordinates), 1), dtype=np.float32)
        stats[:, 0] = tissue_sum / patch_area
        return stats

    def _patch_filter(self, patch_stats):
        """Discard patches with >70% background."""
        tissue_fraction = patch_stats[:, 0]
        background_fraction = 1.0 - tissue_fraction
        return background_fraction <= 0.7

    def _integral_image(self, mask):
        """Summed-area table with zero-padded top row/left col, enabling
        O(1) box-sum queries: sum over [y0:y1, x0:x1) =
        sat[y1,x1] - sat[y0,x1] - sat[y1,x0] + sat[y0,x0].
    
        Built in place at uint32: one allocation instead of the four that
        astype -> pad -> cumsum -> cumsum produced, and half the bytes of
        the previous float64 table.
        """
        h, w = mask.shape
        sat = np.zeros((h + 1, w + 1), dtype=np.uint32)
        inner = sat[1:, 1:]
        np.cumsum(mask, axis=1, out=inner, dtype=np.uint32)
        np.cumsum(inner, axis=0, out=inner)
        return sat
