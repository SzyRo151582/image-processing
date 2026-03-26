import cv2
import numpy as np
import matplotlib.pyplot as plt


# Sinusoidal window
def sinusoidal_window(image_path, output_path):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    height, width = source_image.shape

    y = np.linspace(0, np.pi, height)
    x = np.linspace(0, np.pi, width)

    window = np.outer(np.sin(y), np.sin(x))
    window = (window - np.min(window)) / (np.max(window) - np.min(window))

    transformed_image = (source_image * window).astype(np.uint8)
    cv2.imwrite(output_path, transformed_image)

    figure, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(source_image, cmap="gray")
    ax[0].set_title("Original image")
    ax[0].axis("off")

    ax[1].imshow(transformed_image, cmap="gray")
    ax[1].set_title("Image after using sinusoidal window")
    ax[1].axis("off")

    plt.show()


path = "birds.png"
sinusoidal_window(path, "sinusoidalbirds.png")


def blur_filter(image_path, output_path, kernel):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    filtered_image = cv2.filter2D(image, -1, kernel)
    cv2.imwrite(output_path, filtered_image)

    return filtered_image


blur_kernel = np.ones((3, 3), np.float32) / 9
blurred_image = blur_filter("sinusoidalbirds.png", "smoothbirds.png", blur_kernel)
cv2.imshow("Image after filter smoothing", blurred_image)
cv2.waitKey(0)

first_blurred_image = blur_filter("birds.png", "originalsmoothbirds.png", blur_kernel)
cv2.imshow("Image after filter smoothing", first_blurred_image)
cv2.waitKey(0)
