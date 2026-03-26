import cv2
import numpy

def calculate_global_contrast(source_image):
    max_value = numpy.amax(source_image)
    min_value = numpy.amin(source_image)
    global_contrast = (max_value - min_value) / 256
    return global_contrast


def calculate_local_contrast(source_image):
    image_width = source_image.shape[0]
    image_height = source_image.shape[1]
    number_of_pixels = image_height * image_width
    neighbours_values = []

    for y in range(image_width):
        for x in range(image_height):
            neighbour_pixels = []
            neighbours = 0
            if x + 1 < image_height:
                if y - 1 < image_width:
                # [lewo/prawo, góra/dół]
                    neighbour_pixels.append(source_image[y - 1, x + 1])
                    neighbours += 1
                if y < image_width:
                    neighbour_pixels.append(source_image[y, x + 1])
                    neighbours += 1
                if y + 1 < image_width:
                    neighbour_pixels.append(source_image[y + 1, x + 1])
                    neighbours += 1
            if x - 1 > 0:
                if y - 1 < image_width:
                    neighbour_pixels.append(source_image[y - 1, x - 1])
                    neighbours += 1
                if y < image_width:
                    neighbour_pixels.append(source_image[y, x - 1])
                    neighbours += 1
                if y + 1 < image_width:
                    neighbour_pixels.append(source_image[y + 1, x - 1])
                    neighbours += 1
            if y - 1 < image_width:
                neighbour_pixels.append(source_image[y - 1, x])
                neighbours += 1
            if y + 1 < image_width:
                neighbour_pixels.append(source_image[y + 1, x])
                neighbours += 1

            value = sum(neighbour_pixels) / neighbours
            neighbours_values.append(value)

    local_contrast = sum(neighbours_values) / number_of_pixels
    return local_contrast


imageA = cv2.imread("hornetA.png")
imageB = cv2.imread("hornetB.png")
imageC = cv2.imread("hornetC.png")
gc_imgA = calculate_global_contrast(imageA)
gc_imgB = calculate_global_contrast(imageB)
gc_imgC = calculate_global_contrast(imageC)
print(gc_imgA)
print(gc_imgB)
print(gc_imgC)

lc_imgA = calculate_local_contrast(imageA)
lc_imgB = calculate_local_contrast(imageB)
lc_imgC = calculate_local_contrast(imageC)
print(lc_imgA)
print(lc_imgB)
print(lc_imgC)
