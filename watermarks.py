from sub_func import *
from efficiency import *


def embedding(image_path: str, watermark: list, channel: int):
    blocks, pixels_size, original_pixels_size = prepare_image(image_path, channel)
    watermark = arnold(watermark=watermark)
    T = 200
    K = 3
    for i in range(len(watermark)):
        for j in range(len(watermark)):
            watermark_bit = watermark[i][j]
            first_block_el = blocks[i, j, 3, 3]

            if i != len(blocks) - 1:
                second_i, second_j = i + 1, j
            elif j != len(blocks) - 1:
                second_i, second_j = 0, j + 1
            else:
                second_i, second_j = 0, 0

            second_block_el = blocks[second_i, second_j, 3, 3]
            delta = second_block_el - first_block_el
            mod_strength = max(1, int(modification_strength(blocks[i, j])))
            if watermark_bit == 1:
                if delta > T - K:
                    while delta > T - K:
                        second_block_el -= mod_strength
                        delta = second_block_el - first_block_el

                elif K > delta > -T // 2:
                    while delta < K:
                        second_block_el += mod_strength
                        delta = second_block_el - first_block_el

                elif delta < -T // 2:
                    while delta > -T - K: 
                        second_block_el -= mod_strength
                        delta = second_block_el - first_block_el

            else:
                if delta > T // 2:
                    while delta <= T + K:
                        second_block_el += mod_strength
                        delta = second_block_el - first_block_el

                elif -K < delta < T // 2:
                    while delta >= -K:
                        second_block_el -= mod_strength
                        delta = second_block_el - first_block_el

                elif delta < K - T:
                    while delta <= K - T:
                        second_block_el += mod_strength
                        delta = second_block_el - first_block_el

            blocks[second_i, second_j, 3, 3] = second_block_el

    modified_channel = blocks_to_pixels(blocks, pixels_size, original_pixels_size)
    original_img = Image.open(image_path).convert('RGB')
    original_pixels = np.array(original_img)

    stegopixels = original_pixels.copy()
    stegopixels[:, :, channel] = modified_channel

    # ec = calculate_ec(original_pixels, watermark)
    mse, rmse, psnr = calculate_mse_rmse_psnr(original_pixels, stegopixels)
    ssim_value = calculate_ssim(original_pixels, stegopixels, channel)

    new_img = Image.fromarray(stegopixels)
    new_img.save('stego_' + image_path)

    return new_img, mse, rmse, psnr, ssim_value


def extraction(image_path: str, channel: int):
    blocks, pixels_size, original_pixels_size = prepare_image(image_path, channel)
    T = 200
    K = 3
    watermark = [[0 for _ in range(pixels_size // 8)] for _ in range(pixels_size // 8)]
    for i in range(len(watermark)):
        for j in range(len(watermark)):
            first_block_el = blocks[i, j, 3, 3]

            if i != len(blocks) - 1:
                second_i, second_j = i + 1, j
            elif j != len(blocks) - 1:
                second_i, second_j = 0, j + 1
            else:
                second_i, second_j = 0, 0

            second_block_el = blocks[second_i, second_j, 3, 3]
            delta = second_block_el - first_block_el

            if delta < (-T) or (delta>0 and delta<T):
                watermark[i][j] = 1
            elif delta > T or (delta<0 and delta>(-T)):
                watermark[i][j] = 0

    watermark = inversed_arnold(watermark)
    return watermark
