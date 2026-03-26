import cv2
import numpy as np


def local_thresholding(image_path, region_size):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    height, width = source_image.shape
    threshold_image = np.zeros_like(source_image)

    regions_y = height // region_size[1]
    regions_x = width // region_size[0]

    for i in range(regions_y):
        for j in range(regions_x):
            y_start = i * region_size[1]
            y_end = y_start + region_size[1]
            x_start = j * region_size[0]
            x_end = x_start + region_size[0]

            region = source_image[y_start:y_end, x_start:x_end]

            _, local_threshold = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            threshold_image[y_start:y_end, x_start:x_end] = (region > local_threshold).astype(np.uint8) * 255

    return threshold_image


source_path = "Copernicus.png"
size = (23, 23)
binary_output = local_thresholding(source_path, size)
cv2.imshow("Image after local thresholding", binary_output)
cv2.waitKey(0)
