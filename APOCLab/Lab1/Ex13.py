import numpy
import cv2

dithering_matrix = numpy.array([
    [6, 14, 2, 8],
    [4, 0, 10, 11],
    [12, 15, 5, 1],
    [9, 3, 13, 7]
])
matrix_size = dithering_matrix.shape[0]

def variable_threshold_dithering(source_image):
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
    image_height = source_image.shape[0]
    image_width = source_image.shape[1]

    dithering_image = numpy.zeros((image_height, image_width), dtype=numpy.uint8)
    for y in range(image_height):
       for x in range(image_width):
           pixel = gray_image[y, x] / 255.0
           threshold = dithering_matrix[y % matrix_size, x % matrix_size]
           if pixel > threshold:
               dithering_image[y, x] = 255
           else:
               dithering_image[y, x] = 0

    return dithering_image

image = cv2.imread("rejtan.png")
vtd_image = variable_threshold_dithering(image)
cv2.imshow("rejtan-vtd", vtd_image)
cv2.waitKey(0)
