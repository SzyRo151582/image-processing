import cv2
import numpy as np
import matplotlib.pyplot as plt


def create_histogram(image_path):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    hist = cv2.calcHist([source_image], [0], None, [256], [0, 256])
    plt.plot(hist, color="blue")
    plt.show()


def inverse_histogram(image_path):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    inverted_image = 255 - source_image

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original image")
    plt.imshow(source_image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Image after histogram inversion")
    plt.imshow(inverted_image, cmap="gray")
    plt.axis("off")

    plt.show()

    original_histogram = cv2.calcHist([source_image], [0], None, [256], [0, 256])
    inverted_histogram = cv2.calcHist([inverted_image], [0], None, [256], [0, 256])
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original histogram")
    plt.plot(original_histogram, color="blue")
    plt.xlim([0, 256])

    plt.subplot(1, 2, 2)
    plt.title("Histogram after inversion")
    plt.plot(inverted_histogram, color="blue")
    plt.xlim([0, 256])

    plt.show()


def stretched_histogram(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("The image could not be loaded.")
        exit()

    low_percent = 10
    high_percent = 95

    low_cutoff = np.percentile(image, low_percent)
    high_cutoff = np.percentile(image, high_percent)

    clipped_image = np.clip(image, low_cutoff, high_cutoff)
    stretched_image = ((clipped_image - low_cutoff) / (high_cutoff - low_cutoff) * 255).astype(np.uint8)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Original image")
    plt.imshow(image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Image after histogram stretch")
    plt.imshow(stretched_image, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Stretched histogram")
    plt.hist(stretched_image.ravel(), bins=256, range=(0, 256), color="blue")
    plt.xlabel("Pixel value")
    plt.ylabel("Pixel count")

    plt.tight_layout()
    plt.show()


path = "TurinShroud.png"
inverse_histogram(path)
stretched_histogram(path)
