import cv2
import numpy as np

# ----------------------------
# RGB → YCbCr conversion
# ----------------------------
def convert_rgb_to_ycbcr(image):
    """
    Convert RGB image to YCbCr color space.
    """
    return cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)


# ----------------------------
# Multi-Scale Retinex (MSR)
# ----------------------------
def msr(image, sigma_list=[100, 200, 250]):
    """
    Apply Multi-Scale Retinex (MSR) for illumination normalization.
    """
    image = image.astype(np.float32) + 1.0
    retinex = np.zeros_like(image)

    for sigma in sigma_list:
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        blurred = np.where(blurred == 0, 1e-6, blurred)
        retinex += np.log10(image) - np.log10(blurred)

    retinex /= len(sigma_list)

    retinex = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX)
    return np.uint8(retinex)


# ----------------------------
# Combined preprocessing
# ----------------------------
def ycbcr_msr(image):
    """
    Apply RGB→YCbCr followed by MSR on luminance channel.
    """
    ycbcr = convert_rgb_to_ycbcr(image)
    y, cb, cr = cv2.split(ycbcr)

    y_msr = msr(y)
    merged = cv2.merge([y_msr, cb, cr])

    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)
