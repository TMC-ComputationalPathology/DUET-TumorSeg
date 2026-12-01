import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def render_mask_overlay(
    dataset, slide_ref, mask, downsample=128, thumbnail=None,
    background_fill=(0, 0, 0),       background_alpha=100,
    tissue_fill=(0, 255, 255),       tissue_alpha=100,
    tumor_fill=(255, 0, 0),          tumor_alpha=200,
    title=None, show=True,
):
    """Tint a slide thumbnail with any 0/1/2 class map (GT or prediction)."""
    if thumbnail is None:
        info = next(i for i in dataset.slide_infos if i["slide_ref"] == slide_ref)
        thumbnail = dataset._read_region(
            slide_ref, x=0, y=0,
            width=info["width"], height=info["height"],
            scale=1 / downsample,
        )

    resized = np.array(Image.fromarray(mask).resize(thumbnail.size, Image.NEAREST))

    overlay = np.zeros((*resized.shape, 4), dtype=np.uint8)
    overlay[resized == 0] = (*background_fill, background_alpha)
    overlay[resized == 1] = (*tissue_fill, tissue_alpha)
    overlay[resized == 2] = (*tumor_fill, tumor_alpha)

    result = Image.alpha_composite(
        thumbnail.convert("RGBA"), Image.fromarray(overlay, mode="RGBA")
    ).convert("RGB")

    if show:
        plt.figure(figsize=(10, 10))
        plt.imshow(result)
        plt.axis("off")
        plt.title(title or str(slide_ref))
        plt.show()

    return result
