import cv2
import numpy as np


def zhang_suen_thinning(source_image):
    image = source_image.copy() // 255
    iteration = 0

    while True:
        iteration += 1
        marker = np.zeros(image.shape, np.uint8)
        for i in range(1, image.shape[0] - 1):
            for j in range(1, image.shape[1] - 1):
                structural_element = get_neighbours(image, i, j)
                if (structural_element[0] == 1 and
                        2 <= sum(structural_element[1:]) <= 6 and
                        transitions(structural_element) == 1 and
                        structural_element[1] * structural_element[3] * structural_element[5] == 0 and
                        structural_element[3] * structural_element[5] * structural_element[7] == 0):
                    marker[i, j] = 1

        image = (image.astype(np.int32) - marker.astype(np.int32)).clip(0, 1).astype(np.uint8)
        print(f"Iteration {iteration}, changed pixels: {np.sum(marker)}")

        marker = np.zeros(image.shape, np.uint8)
        for i in range(1, image.shape[0] - 1):
            for j in range(1, image.shape[1] - 1):
                structural_element = get_neighbours(image, i, j)
                if (structural_element[0] == 1 and
                        2 <= sum(structural_element[1:]) <= 6 and
                        transitions(structural_element) == 1 and
                        structural_element[1] * structural_element[3] * structural_element[7] == 0 and
                        structural_element[1] * structural_element[5] * structural_element[7] == 0):
                    marker[i, j] = 1

        image = (image.astype(np.int32) - marker.astype(np.int32)).clip(0, 1).astype(np.uint8)

        if np.sum(marker) <= 0:
            break

    return image * 255


def get_neighbours(image, i, j):
    return [image[i, j], image[i, j + 1], image[i + 1, j + 1],
            image[i + 1, j], image[i + 1, j - 1], image[i, j - 1],
            image[i - 1, j - 1], image[i - 1, j], image[i - 1, j + 1]]


def transitions(structural_element):
    sequence = [structural_element[1], structural_element[2], structural_element[3],
                structural_element[4], structural_element[5], structural_element[6],
                structural_element[7], structural_element[8]]
    count = 0

    for i in range(len(sequence)):
        if sequence[i] == 0 and sequence[(i + 1) % len(sequence)] == 1:
            count += 1

    return count


if __name__ == "__main__":
    input_path = "rabbit.png"
    image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

    skeleton = zhang_suen_thinning(binary)
    result = cv2.bitwise_not(skeleton)

    cv2.imshow("Skeleton of the image", result)
    cv2.waitKey(0)
