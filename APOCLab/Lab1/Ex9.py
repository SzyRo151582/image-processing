import cv2
import numpy

def scale_image_nearest_neighbour(source_image, new_height, new_width):
    source_height = source_image.shape[0]
    source_width = source_image.shape[1]
    new_image = numpy.zeros((new_height, new_width, source_image.shape[2]), dtype=numpy.uint8)

    height_ratio = source_height / new_height
    width_ratio = source_width / new_width

    for i in range(new_height):
        for j in range(new_width):
            x = round(j * width_ratio) - 1
            y = round(i * height_ratio) - 1
            new_image[i, j] = source_image[y, x]

    return new_image

image = cv2.imread("bluemonster.png")
nn_image = scale_image_nearest_neighbour(image, 360, 600)

cv2.imshow("bluemonster-nn", nn_image)
cv2.waitKey(0)

def two_nearest_neighbour_scale(source_image, new_height, new_width):
    source_height = source_image.shape[0]
    source_width = source_image.shape[1]
    new_image = numpy.zeros((new_height, new_width, source_image.shape[2]), dtype=numpy.uint8)

    height_ratio = source_height / new_height
    width_ratio = source_width / new_width

    for i in range(new_height):
        for j in range(new_width):
            x = round(j * width_ratio) - 1
            y = round(i * height_ratio) - 1

            x1 = min(x + 1, source_width - 1)
            y1 = min(y + 1, source_height - 1)

            pixel1 = source_image[y, x]
            pixel2 = source_image[y1, x1]

            new_image[i, j] = (pixel1.astype(numpy.int32) + pixel2.astype(numpy.int32)) / 2

    return new_image

nn2_image = two_nearest_neighbour_scale(image, 360, 600)
cv2.imshow("bluemonster-nn2", nn2_image)
cv2.waitKey(0)

def bilinear_four_pixels(source_image, new_height, new_width):
    source_height = source_image.shape[0]
    source_width = source_image.shape[1]
    new_image = numpy.zeros((new_height, new_width, source_image.shape[2]), dtype=numpy.uint8)

    height_ratio = source_height / new_height
    width_ratio = source_width / new_width

    for i in range(new_height):
        for j in range(new_width):
            x = width_ratio * j
            y = height_ratio * i

            x1, y1 = int(x), int(y)
            x2 = min(x1 + 1, source_width - 1)
            y2 = min(y1 + 1, source_height - 1)

            neighbours = numpy.array([source_image[y1, x1], source_image[y1, x2], source_image[y2, x1], source_image[y2, x2]])
            minimal_value = numpy.min(neighbours, axis=0)
            maximal_value = numpy.max(neighbours, axis=0)
            pixel = (minimal_value + maximal_value) / 2

            new_image[i, j] = pixel.astype(numpy.uint8)

    return new_image

bi_image = bilinear_four_pixels(image, 360, 600)
cv2.imshow("bluemonster-bi", bi_image)
cv2.waitKey(0)
