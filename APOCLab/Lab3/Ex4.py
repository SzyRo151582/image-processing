import numpy as np
import cv2


# Thresholding using Otsu method
def otsu_thresholding(source_image):
    ret, threshold = cv2.threshold(source_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(ret)

    return threshold


image = cv2.imread("roses.png", cv2.IMREAD_GRAYSCALE)


otsu_image = otsu_thresholding(image)
cv2.imshow("Thresholding using Otsu method", otsu_image)
cv2.waitKey(0)

# Tricolor thresholding using Otsu method
def three_class_otsu_thresholding(source_image, delta_condition):
    previous_threshold = 0
    new_threshold, img = cv2.threshold(source_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    while abs(new_threshold - previous_threshold) >= delta_condition:
        previous_threshold = new_threshold

        histogram, bins = np.histogram(source_image, bins=256, range=(0, 256))

        black_pixels = source_image[source_image <= new_threshold]
        white_pixels = source_image[source_image > new_threshold]

        mean_black = np.mean(black_pixels) if len(black_pixels) > 0 else 0
        mean_white = np.mean(white_pixels) if len(white_pixels) > 0 else 255

        filtered_histogram = np.zeros_like(histogram)
        for i in range(256):
            if mean_black <= i <= mean_white:
                filtered_histogram[i] = histogram[i]

        total = np.sum(filtered_histogram)
        if total == 0: break

        cumulative_sum = np.cumsum(filtered_histogram * np.arange(256))
        new_threshold = cumulative_sum[-1] / total
        print(abs(new_threshold - previous_threshold))

    _, thresholded_image = cv2.threshold(source_image, int(new_threshold), 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imshow("Tricolor thresholding using Otsu method", thresholded_image)

    print(f"End Otsu threshold - {new_threshold}")
    return new_threshold


three_class_otsu_thresholding(image, 2)

# Local thresholding with Otsu method with neighbors
def local_otsu_thresholding(source_image, window_size):
    if len(source_image.shape) == 3:
        source_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)

    image_height = source_image.shape[1]
    image_width = source_image.shape[0]

    half_size = window_size // 2
    padded_image = cv2.copyMakeBorder(source_image, half_size, half_size, half_size, half_size, cv2.BORDER_REFLECT)

    result = np.zeros_like(source_image, dtype=np.uint8)

    for y in range(image_width):
        for x in range(image_height):
            neighbours = padded_image[y:y + window_size, x:x + window_size]
            local_threshold, _ = cv2.threshold(neighbours, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            result[y, x] = 255 if source_image[y, x] > local_threshold else 0

    return result

local_otsu_image = local_otsu_thresholding(image, 11)
cv2.imshow("Local thresholding", local_otsu_image)
cv2.waitKey(0)
