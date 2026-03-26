import numpy as np
import matplotlib.pyplot as plt
import cv2
import scipy

def van_cittert_deconvolution(source_path, psf, iterations):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
    source_image = source_image.astype(np.float32)

    psf = psf / psf.sum()
    estimated = source_image.copy()

    for i in range(iterations):
        convolved_image = scipy.signal.convolve2d(estimated, psf, mode="same", boundary="symm")
        correction = source_image - convolved_image
        estimated += correction

    return np.clip(estimated, 0, 255)

path = "filtered_stork.png"
image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

pascal_1d = np.array([1, 4, 6, 4, 1], dtype=np.float32)
psf = np.outer(pascal_1d, pascal_1d)
psf /= psf.sum()

two_iterations = van_cittert_deconvolution(path, psf, 2)
five_iterations = van_cittert_deconvolution(path, psf, 5)
fifteen_iterations = van_cittert_deconvolution(path, psf, 15)

plt.figure(figsize=(12, 6))
plt.subplot(2, 2, 1)
plt.title("Input image")
plt.imshow(image, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.title("Image after 2 iterations")
plt.imshow(two_iterations, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.title("Image after 5 iterations")
plt.imshow(five_iterations, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.title("Image after 15 iterations")
plt.imshow(fifteen_iterations, cmap="gray")
plt.axis("off")

plt.show()

difference_two = np.abs(image.astype(np.float32) - two_iterations.astype(np.float32))
difference_five = np.abs(image.astype(np.float32) - five_iterations.astype(np.float32))
difference_fifteen = np.abs(image.astype(np.float32) - fifteen_iterations.astype(np.float32))

cv2.imwrite("Fifteen_iterations_stork.png", fifteen_iterations)

plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.title("Difference image after 2 iterations")
plt.imshow(difference_two, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Difference image after 5 iterations")
plt.imshow(difference_five, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Difference image after 15 iterations")
plt.imshow(difference_fifteen, cmap="gray")
plt.axis("off")

plt.show()
