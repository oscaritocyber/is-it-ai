"""Strength of the period-2px trace at native pixels (the extension must reproduce this exactly).

High-pass (image minus Gaussian blur, sigma 1), clipped to +-12, on up to four 512x512 crops; mean of their
normalised power spectra; log power at the horizontal and vertical Nyquist frequencies minus the 5x5 median
around them. None when the picture is smaller than 512 px or flat.
"""
import cv2
import numpy as np

N = 512
CROPS = ((.25, .25), (.25, .75), (.75, .25), (.75, .75))


def peak_strength(image):
    """PIL image -> float or None."""
    if min(image.size) < N:
        return None
    gray = np.asarray(image.convert('L'), np.float32)
    h, w = gray.shape
    window = np.outer(np.hanning(N), np.hanning(N))
    total = 0
    for fy, fx in CROPS:
        y, x = int((h-N)*fy)//16*16, int((w-N)*fx)//16*16      # aligned, so a grid keeps its phase
        crop = gray[y:y+N, x:x+N]
        residual = np.clip(crop-cv2.GaussianBlur(crop, (0, 0), 1.0), -12, 12)*window
        power = np.abs(np.fft.fft2(residual))**2
        if not power.sum() > 0:
            return None
        total = total+power/power.sum()
    shifted = np.fft.fftshift(np.log(total/len(CROPS)+1e-20).astype(np.float32))
    excess = np.fft.ifftshift(shifted-cv2.medianBlur(shifted, 5))
    return float((excess[0, N//2]+excess[N//2, 0])/2)
