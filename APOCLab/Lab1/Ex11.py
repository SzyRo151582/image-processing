import cv2
import numpy


def floyd_steinberg_dithering(source_image):
    image_width = source_image.shape[0]
    image_height = source_image.shape[1]
    dithering_image = source_image.astype(numpy.float32) / 255.0

    for y in range(image_width):
        for x in range(image_height):
            old_pixel = dithering_image[y, x]
            new_pixel = numpy.round(old_pixel)
            dithering_image[y, x] = new_pixel
            difference_error = old_pixel - new_pixel

            if x + 1 < image_height:
                dithering_image[y, x + 1] += difference_error * 7 / 16.0
            if y + 1 < image_width:
                if x > 0:
                    dithering_image[y + 1, x - 1] += difference_error * 3 / 16.0
                dithering_image[y, x] += difference_error * 5 / 16.0
                if x + 1 < image_height:
                    dithering_image[y + 1, x + 1] += difference_error * 1 / 16.0

    return numpy.clip(dithering_image * 255, 0, 255).astype(numpy.uint8)


image = cv2.imread("rejtan.png", cv2.IMREAD_GRAYSCALE)


fs_image = floyd_steinberg_dithering(image)
ret, thresh1 = cv2.threshold(fs_image, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("rejtan-fsd", thresh1)
cv2.waitKey(0)

def dynamic_fs_dithering(source_image, grayscale_mapping):
    image_width = source_image.shape[0]
    image_height = source_image.shape[1]

    def get_gray_color(value):
        for (low, high), gray in grayscale_mapping.items():
            if low <= value <= high:
                return gray
        return value

    for y in range(image_width):
        for x in range(image_height):
            old_pixel = source_image[y, x]
            new_pixel = get_gray_color(old_pixel)
            source_image[y, x] = new_pixel
            error = old_pixel - new_pixel

            if x + 1 < image_height:
                source_image[y, x + 1] += error * 7 / 16.0
            if x - 1 >= 0 and y + 1 < image_width:
                source_image[y + 1, x - 1] += error * 3 / 16.0
            if y + 1 < image_width:
                source_image[y + 1, x] += error * 5 / 16.0
            if x + 1 < image_height and y + 1 < image_width:
                source_image[y + 1, x + 1] += error * 1 / 16.0

    return numpy.clip(source_image, 0, 255).astype(numpy.uint8)

grayscale_map = {
    (0, 20): 0,
    (21, 40): 64,
    (41, 60): 128,
    (61, 120): 192,
    (121, 255): 255
}
dfs_image = dynamic_fs_dithering(image, grayscale_map)
cv2.imshow("rejtan-fsd2", dfs_image)
cv2.waitKey(0)


def judice_ninke_dithering(source_image):
    image_width = source_image.shape[0]
    image_height = source_image.shape[1]
    dithering_image = source_image.astype(numpy.float32) / 255.0

    for y in range(image_width):
        for x in range(image_height):
            old_pixel = dithering_image[y, x]
            new_pixel = numpy.round(old_pixel)
            dithering_image[y, x] = new_pixel
            difference_error = old_pixel - new_pixel

            if x + 1 < image_height:
                dithering_image[y, x + 1] += difference_error * 7 / 48
            if x + 2 < image_height:
                dithering_image[y, x + 2] += difference_error * 5 / 48
            if y + 1 < image_width:
                if x - 2 < image_width:
                    dithering_image[y + 1, x - 2] += difference_error * 5 / 48
                if x - 1 < image_width:
                    dithering_image[x - 1, y + 1] += difference_error * 3 / 48
                if x < image_width:
                    dithering_image[x, y + 1] += difference_error * 7 / 48
                if x + 1 < image_width:
                    dithering_image[x + 1, y + 1] += difference_error * 5 / 48
                if x + 2 < image_width:
                    dithering_image[x + 2, y + 1] += difference_error * 3 / 48
            if y + 2 < image_height:
                if x - 2 < image_width:
                    dithering_image[x - 2, y + 2] += difference_error * 1 / 48
                if x - 1 < image_width:
                    dithering_image[x - 1, y + 2] += difference_error * 3 / 48
                if x < image_width:
                    dithering_image[x, y + 2] += difference_error * 5 / 48
                if x + 1 < image_width:
                    dithering_image[x + 1, y + 2] += difference_error * 2 / 48
                if x + 2 < image_width:
                    dithering_image[x + 2, y + 2] += difference_error * 1 / 48

    return numpy.clip(dithering_image * 255, 0, 255).astype(numpy.uint8)


jn_image = judice_ninke_dithering(image)
ret2, thresh2 = cv2.threshold(jn_image, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("rejtan-jnd", thresh2)
cv2.waitKey(0)


def dynamic_jjn_dithering(source_image, grayscale_mapping):
    image_height = source_image.shape[0]
    image_width = source_image.shape[1]

    jjn_matrix = numpy.array([
        [0, 0, 0, 7, 5],
        [3, 5, 7, 5, 3],
        [1, 3, 5, 3, 1]
    ]) / 48.0

    def find_gray_color(value):
        for (low, high), gray in grayscale_mapping.items():
            if low <= value <= high:
                return gray
        return value

    for y in range(image_height):
        for x in range(image_width):
            old_pixel = source_image[y, x]
            new_pixel = find_gray_color(old_pixel)
            source_image[y, x] = new_pixel
            error = old_pixel - new_pixel

            for dy in range(3):
                for dx in range(5):
                    ny, nx = y + dy, x + dx - 2
                    if 0 <= ny < image_height and 0 <= nx < image_width:
                        source_image[ny, nx] += error * jjn_matrix[dy, dx]

    return numpy.clip(source_image, 0, 255).astype(numpy.uint8)


grayscale_map = {
    (0, 20): 0,
    (21, 40): 64,
    (41, 60): 128,
    (61, 120): 192,
    (121, 255): 255
}
djjn_image = dynamic_jjn_dithering(image, grayscale_map)
cv2.imshow("rejtan-jjnd2", djjn_image)
cv2.waitKey(0)
