import cv2
import numpy as np
import matplotlib.pyplot as plt

def apply_clut(source_image, clut):
    image_bgr = cv2.cvtColor(source_image, cv2.COLOR_GRAY2BGR)
    return cv2.LUT(image_bgr, clut)

def create_first_clut():
    clut = np.zeros((256, 1, 3), dtype=np.uint8)

    for i in range(32):
        clut[i] = [0, 0, int(128 + (127 / 31) * i)]
    for i in range(32, 96):
        clut[i] = [0, 0, 255]
    for i in range(96, 160):
        clut[i] = [0, 0, int(255 - (255 / 63) * (i - 96))]

    return clut

def create_second_clut():
    clut = np.zeros((256, 1, 3), dtype=np.uint8)

    for i in range(31, 96):
        clut[i] = [int((255 / 64) * (i - 31)), 0, 0]
    for i in range(96, 160):
        clut[i] = [255, 0, 0]
    for i in range(160, 224):
        clut[i] = [int(255 - (255 / 63) * (i - 160)), 0, 0]

    return clut

def create_third_clut():
    clut = np.zeros((256, 1, 3), dtype=np.uint8)

    for i in range(95, 160):
        clut[i] = [0, int((255 / 64) * (i - 95)), 0]
    for i in range(160, 224):
        clut[i] = [0, 255, 0]
    for i in range(224, 256):
        clut[i] = [0, int(255 - (255 / 63) * (i - 224)), 0]

    return clut

def create_medical_image_clut(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    cluts = [create_first_clut(), create_second_clut(), create_third_clut()]
    transformed_images = [apply_clut(image, clut) for clut in cluts]

    titles = ["Original", "CLUT 1 (blue)", "CLUT 2 (red)", "CLUT 3 (green)"]

    plt.figure(figsize=(10, 5))
    for i in range(4):
        plt.subplot(1, 4, i + 1)
        plt.imshow(cv2.cvtColor(transformed_images[i - 1], cv2.COLOR_BGR2RGB) if i > 0 else image, cmap="gray" if i == 0 else None)
        plt.title(titles[i])
        plt.axis("off")
    plt.show()

    merged_image = sum(transformed_images) // len(transformed_images)
    cv2.imshow("CLUT in medical w imaging", merged_image)
    cv2.waitKey(0)

path = "HyperboleSkull.png"
create_medical_image_clut(path)
