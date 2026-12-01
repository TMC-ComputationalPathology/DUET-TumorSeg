import sys
import time

import cv2
import numpy as np
from pma_python import core


BILATERAL1_ARGS = {"d": 40, "sigmaColor": 100, "sigmaSpace": 150}
THRESH1_ARGS = {"thresh": 0, "maxval": 255, "type": cv2.THRESH_TRUNC + cv2.THRESH_OTSU}
THRESH2_ARGS = {"thresh": 0, "maxval": 255, "type": cv2.THRESH_OTSU}


def TissueRegions_withfat_v2(slide, sessionID, scale):
    # t1 = time.perf_counter()
    imgread = False
    i = 0
    while not imgread:
        try:
            (w, h) = core.get_pixel_dimensions(slide, sessionID=sessionID)
            img = np.array(core.get_region(slide, x=0, y=0, width=w, height=h, scale=scale, sessionID=sessionID))[:, :, 0:3]
            imgread = True
        except:
            i += 1
            print(slide)
            print(f"[{slide}] attempt {i+1} failed: {type(e).__name__}: {e}")
            time.sleep(2)
            imgread = False
        if i == 10:
            return None, "Image could not be read from PMA"
            sys.exit(5)

    #img = highPassFilter(img)
    # print("read image from pma:", round(time.perf_counter()-t1,2))
    # print("starting background detection")

    img_temp = img

    img_hsv = cv2.cvtColor(img_temp, cv2.COLOR_RGB2HSV)
    lower_red = np.array([100, 20, 0])
    upper_red = np.array([180, 255, 255])
    mask_red = cv2.inRange(img_hsv, lower_red, upper_red)

    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower_blue = np.array([0, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(img_hsv, lower_blue, upper_blue)

    img_hsv = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
    blue_patch = cv2.bitwise_and(img, img, mask=mask_blue)
    img = img - blue_patch

    m = cv2.bitwise_and(img, img, mask=mask_red)
    im_fill = img.copy()
    im_fill[mask_red == 0] = 233

    image = img.copy()
    shape = img.shape
    gray = cv2.cvtColor(im_fill, cv2.COLOR_RGB2GRAY)

    gray = cv2.medianBlur(gray, 5)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    blur_final = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)

    blur1 = cv2.bilateralFilter(blur_final, **BILATERAL1_ARGS)
    blur_final = cv2.bilateralFilter(blur1, **BILATERAL1_ARGS)
    blur_final = cv2.bilateralFilter(blur_final, **BILATERAL1_ARGS)

    _, thresh = cv2.threshold(blur_final, **THRESH1_ARGS)
    _, thresh = cv2.threshold(thresh, **THRESH2_ARGS)

    return thresh
