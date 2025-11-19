from PIL import Image, ImageFilter
import numpy as np
from efficiency import *
from watermarks import *
import matplotlib.pyplot as pyplot


def test_robustness(image, watermark, channel):
    def add_noise(img):
        arr = np.array(img)
        noise = np.random.randint(-20, 20, arr.shape, dtype=np.int16)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)

    distortions = {
        'original': lambda img: img.copy(),
        'jpeg_100': lambda img: (img.save('jpeg100.jpg', quality=100), Image.open('jpeg100.jpg'))[1],
        'jpeg_20': lambda img: (img.save('jpeg20.jpg', quality=20), Image.open('jpeg20.jpg'))[1],
        'blur': lambda img: img.filter(ImageFilter.GaussianBlur(1)),
        'noise': lambda img: add_noise(img)
    }

    results = []
    original_img = Image.open(image)
    watermark = np.array(watermark, dtype=np.float64)

    for name, distort in distortions.items():
        if name != 'original':
            processed_img = distort(original_img.copy())
            
            processed_path = f'{name}_{image}'
            processed_img.save(processed_path, format='PNG')
        else:
            processed_path = image
        
        extracted = np.array(extraction(processed_path, channel), dtype=np.float64)
        ber = calculate_ber(watermark, extracted)
        ncc = calculate_ncc(watermark, extracted)
        
        results.append({
            'distortion': name,
            'ber': ber,
            'ncc': ncc,
        })
    
    for res in results:
        print(f"{res['distortion']}: BER = {res['ber']:.4f}, NCC = {res['ncc']:.4f}")


# def build_histogram(image, stegoimage, option):
#     img = Image.open(image).convert('RGB')
#     stegoimg = Image.open(stegoimage).convert('RGB')
    
#     if option == '1':
#         colour = 0
#     elif option == '2':
#         colour = 1
#     elif option == '3':
#         colour = 2

#     pixels = np.array(img)[:, :, colour].flatten()
#     stegopixels = np.array(stegoimg)[:, :, colour].flatten()

#     pyplot.figure(figsize=(12, 6))

#     pyplot.subplot(1, 2, 1)
#     pyplot.hist(pixels, bins=256, range=(0, 256), color='red', alpha=0.7)
#     pyplot.title(f'Оригинальное изображение')
#     pyplot.xlabel('Значение пикселя')
#     pyplot.ylabel('Частота')
    
#     # Гистограмма стегоизображения
#     pyplot.subplot(1, 2, 2)
#     pyplot.hist(stegopixels, bins=256, range=(0, 256), color='blue', alpha=0.7)
#     pyplot.title(f'Стегоизображение')
#     pyplot.xlabel('Значение пикселя')
#     pyplot.ylabel('Частота')
    
#     pyplot.tight_layout()
#     pyplot.show()