from watermarks import *
from experiments import *
from efficiency import *
import random
import matplotlib.pyplot as plt
import csv


while True:
    operation = input('Choose an operation you want to implement:\n1. Embedding\n2. Extraction\n3. Experiments\nEnter a number between 1, 2, 3 only: ')
    if operation == '1':
        image = input('\nEnter the path to or the name of your image you want to embed a watermark in: ')
        print('\nEnter the watermark you want to embed: ')
        option = input('\nEnter the colour of a pixel:\n1. "Red"\n2. "Green"\n3. "Blue"\nEnter a number between 1, 2, 3 only: ')
        if option == '1':
            channel = 0
        elif option == '2':
            channel = 1
        elif option == '3':
            channel = 2

        # for testing only
        blocks, image_size, original_image_size = prepare_image(image, channel)
        watermark = [[random.randint(0, 1) for _ in range(image_size // 8)] for _ in range(image_size // 8)]
        with open('watermark.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(watermark)

        # print(f'\nYour watermark:')
        # for i in range(len(watermark)):
        #     print('\n')
        #     for j in range(len(watermark)):
        #         print(watermark[i][j], end=' ')
        # print('\n\n')

        # for testing only
    
        _, mse, rmse, psnr, ssim_value = embedding(image_path=image, watermark=watermark, channel=channel)
        print(f'\nMSE: {mse}\nRMSE: {rmse}\nPSNR: {psnr}\nSSIM: {ssim_value}')
        print(f'\nYour stegoimage is in the stego_{image} file\n\n\n')
    
    elif operation == '2':
        stegoimage = input('\nEnter the path to or the name of your image you want to extract a watermark from: ')
        option = input('\nEnter the colour of a pixel:\n1. "Red"\n2. "Green"\n3. "Blue"\nEnter a number between 1, 2, 3 only: ')
        if option == '1':
            channel = 0
        elif option == '2':
            channel = 1
        elif option == '3':
            channel = 2
        extracted = extraction(stegoimage, channel)
        extracted_array = np.array(extracted, dtype=np.float64)

        with open('watermark.csv', 'r', newline='') as file:
            reader = csv.reader(file)
            watermark = [list(map(int, row)) for row in reader]

        watermark_array = np.array(watermark, dtype=np.float64)

        # print(f'\nYour extracted watermark:')
        # for i in range(len(extracted)):
        #     print('\n')
        #     for j in range(len(extracted)):
        #         print(extracted[i][j], end=' ')
        # print('\n\n')
        ber = calculate_ber(watermark_array, extracted_array)
        ncc = calculate_ncc(watermark_array, extracted_array)
        print(f'\nBER = {ber}, NCC = {ncc}\n')

    elif operation == '3':
        experiment = input('\nChoose an experiment you want to do:\n1. Evaluating of embed invisibility\n2. Extracting embedded info in the absense of post-processing and in the presence of one\n Enter a number between 1, 2 only: ')

        image = input('\nEnter the path to or the name of your image you want to embed a message in: ')
        option = input('\nEnter the colour of a pixel:\n1. "Red"\n2. "Green"\n3. "Blue"\n Enter a number between 1, 2, 3 only: ')
        if option == '1':
            channel = 0
        elif option == '2':
            channel = 1
        elif option == '3':
            channel = 2

        print('\nEnter the message you want to embed: ')
        # for testing only
        blocks, image_size, original_image_size = prepare_image(image, channel)
        watermark = [[random.randint(0, 1) for _ in range(image_size // 8)] for _ in range(image_size // 8)]
        # for testing only
        if experiment == '1':
            _, mse, rmse, psnr, ssim_value = embedding(image_path=image, watermark=watermark, channel=channel)

            print(f'\nMSE: {mse}\nRMSE: {rmse}\nPSNR: {psnr}\nSSIM: {ssim_value}\n\n')

        elif experiment == '2':
            # for testing only
            blocks, image_size, original_image_size = prepare_image(image, channel)
            watermark = [[random.randint(0, 1) for _ in range(image_size // 8)] for _ in range(image_size // 8)]
            print(f'\nYour watermark:')
            for i in range(len(watermark)):
                print('\n')
                for j in range(len(watermark)):
                    print(watermark[i][j], end=' ')
            print('\n\n')
            # for testing only

            embedding(image_path=image, watermark=watermark, channel=channel)
            test_robustness(image='stego_'+image, watermark=watermark, channel=channel)
            print()