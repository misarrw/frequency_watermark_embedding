from PIL import Image
import numpy as np
from scipy.fftpack import dct, idct
from random import randint


def prepare_image(img_path: str, channel: int):
    img = Image.open(img_path).convert('RGB')
    pixels = np.array(img, dtype=np.float64)

    channel_pixels = pixels[:, :, channel].copy()

    channel_pixels = check_pixels(channel_pixels)


    channel_pixels = channel_pixels - 128

    blocks = pixels_to_blocks(channel_pixels)
    for i in range(len(blocks)):
        for j in range(len(blocks[0])):
            blocks[i][j] = dct(blocks[i][j], norm='ortho')

    return blocks, channel_pixels.shape[0], img.size[0]


def check_pixels(pixels):
    if pixels.shape[0] != pixels.shape[1]:
        raise ValueError('Your image is not square')
    
    pixels_size = pixels.shape[0]
    
    if pixels_size % 8 > 0:
        new_size = pixels_size + (8 - pixels_size % 8)
        new_pixels = np.random.randint(0, 256, (new_size, new_size)).astype(np.float64)
        new_pixels[:pixels_size, :pixels_size] = pixels
        return new_pixels
    
    return pixels


def pixels_to_blocks(pixels: np.ndarray):
    blocks_per_row = pixels.shape[0] // 8
    blocks = np.zeros((blocks_per_row, blocks_per_row, 8, 8), dtype=np.float64)

    for i in range(blocks_per_row):
        for j in range(blocks_per_row):
            blocks[i, j] = pixels[i*8:(i+1)*8, j*8:(j+1)*8]

    return blocks



def arnold(watermark: list):
    watermark_size = len(watermark)
    result = [[0 for _ in range(watermark_size)] for _ in range(watermark_size)]
    for i in range(watermark_size):
        for j in range(watermark_size):
            new_i = (i + j) % watermark_size
            new_j = (i + 2*j) % watermark_size
            result[new_i][new_j] = watermark[i][j]
    return result


def inversed_arnold(watermark: list):
    watermark_size = len(watermark)
    result = [[0 for _ in range(watermark_size)] for _ in range(watermark_size)]
    for i in range(watermark_size):
        for j in range(watermark_size):
            new_i = (2*i - j) % watermark_size
            new_j = (j - i) % watermark_size
            result[new_i][new_j] = watermark[i][j]
    return result


def modification_strength(block: np.ndarray):
    ac_factors = [block[1][2], block[2][1], block[2][2], block[1][3], block[1][4], block[2][3], block[3][2], block[3][1], block[4][1]]
    mediana = np.median(ac_factors)
    dc_factor = block[0][0]
    Z = 2

    if abs(dc_factor) > 1000 or abs(dc_factor) < 1:
        return max(1, abs(Z * mediana))
    else:
        return max(1, abs(Z * (dc_factor - mediana) / max(1, abs(dc_factor))))


def blocks_to_pixels(blocks: np.ndarray, pixels_size: int, original_pixels_size: int):
    stegopixels = np.zeros((pixels_size, pixels_size), dtype=np.float64)

    for i in range(blocks.shape[0]):
        for j in range(blocks.shape[1]):
            block = idct(blocks[i, j], norm='ortho')
            stegopixels[i*8:(i+1)*8, j*8:(j+1)*8] = block

    stegopixels = np.round(stegopixels + 128)
    stegopixels = np.clip(stegopixels, 0, 255).astype(np.uint8)
    stegopixels = stegopixels[:original_pixels_size, :original_pixels_size]

    return stegopixels

    
def insert_the_key():
    try:
        key = []
        while True:
            line = input().split()
            if line[0] == 'end':
                break
            int_line = [int(number) for number in line]
            key.append(int_line)
        for line in key:
            if len(line) != len(key):
                print('\nYour matrix-key should have an equal number of elements both in lines and rowes.\nTry again, considering the rules:')
                return insert_the_key()
        return key
    except ValueError or linalg.LinAlgError:
        print('\nSomething is definetely wrong. Are you trying to type something else instead of components of your key?\nTry again:')
        return insert_the_key()