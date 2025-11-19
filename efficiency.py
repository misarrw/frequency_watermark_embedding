import math
import numpy as np
from scipy.ndimage import uniform_filter


def calculate_ec(img, watermark):
    pixels = np.array(img, dtype=np.float64)
    watermark = np.array(img, dtype=np.float64)
    height1, width1 = pixels.size
    total_pixels = height1 * width1
    height2, width2 = watermark.size
    total_watermark = height2 * width2
    return total_watermark / total_pixels


def calculate_mse_rmse_psnr(pixels: list, stegopixels: list):
    mse = np.mean((pixels - stegopixels) ** 2)
    rmse = math.sqrt(mse)
    if mse == 0:
        return 0, 0, 0.0
    psnr = 10 * math.log10((255.0**2) / mse)

    return mse, rmse, psnr


def calculate_ssim(pixels: list, stegopixels: list, channel: str, window_size=11):

    img = pixels[:, :, channel].astype(np.float64)
    stegoimg = stegopixels[:, :, channel].astype(np.float64)

    K1 = 0.01
    K2 = 0.03
    L = 255
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    average_img = uniform_filter(img, size=window_size)
    average_stego = uniform_filter(stegoimg, size=window_size)

    disp_img = uniform_filter(img ** 2, size=window_size) - average_img**2
    disp_stego = uniform_filter(stegoimg ** 2, size=window_size) - average_stego**2
    disp_image_stego = uniform_filter(img*stegoimg, size=window_size) - average_stego*average_img

    numerator = (2 * average_img * average_stego + C1) * (2 * disp_image_stego + C2)
    denominator = (average_img**2 + average_stego**2 + C1) * (disp_img + disp_stego + C2)
    
    ssim_map = numerator / denominator
    return np.mean(ssim_map)


def calculate_ber(original: np.array, extracted: np.array):
    errors = np.sum(original != extracted)
    total_bits = original.size
    return errors / total_bits


def calculate_ncc(original: np.array, extracted: np.array):
    if original.shape != extracted.shape:
        raise ValueError("Original and extracted arrays must have the same shape.")

    original_flat = original.ravel()
    extracted_flat = extracted.ravel()

    numerator = np.dot(original_flat, extracted_flat)
    denominator = np.linalg.norm(original_flat) * np.linalg.norm(extracted_flat)

    if denominator == 0:
        return 0.0

    return numerator / denominator




    