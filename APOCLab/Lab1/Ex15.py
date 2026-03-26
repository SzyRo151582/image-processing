import numpy
import cv2

bayer_matrix = (1/64) * numpy.array([
    [0, 48, 12, 60, 3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [8, 56, 4, 52, 11, 59, 7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [2, 50, 14, 62, 1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58, 6, 54, 9, 57, 5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21]
])

def bayer_dithering(source_image):
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
    normalized_image = gray_image / 255.0

    image_height = normalized_image.shape[0]
    image_width = normalized_image.shape[1]

    dithered_image = numpy.zeros((image_height, image_width), dtype=numpy.uint8)
    for y in range(image_height):
        for x in range(image_width):
            threshold = bayer_matrix[y % 8, x % 8]
            dithered_image[y, x] = 255 if normalized_image[y, x] > threshold else 0

    return dithered_image

image = cv2.imread("rejtan.png")
bd_image = bayer_dithering(image)
cv2.imshow("rejtan-bd", bd_image)
cv2.waitKey(0)

def bayer_dithering2(source_image):
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
    normalized_image = gray_image / 255.0

    image_height = normalized_image.shape[0]
    image_width = normalized_image.shape[1]

    dithered_image = numpy.zeros((image_height, image_width), dtype=numpy.uint8)
    gray_levels = numpy.array([50, 100, 150, 200])

    for y in range(image_height):
        for x in range(image_width):
            pixel_value = normalized_image[y, x]
            gray_pixel = int(pixel_value * len(gray_levels))
            gray_pixel = min(gray_pixel, len(gray_levels) - 1)
            dithered_image[y, x] = gray_levels[gray_pixel]

    return dithered_image

bd2_image = bayer_dithering2(image)
cv2.imshow("rejtan-bd2", bd2_image)
cv2.waitKey(0)
