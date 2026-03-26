import cv2
import numpy as np


def extract_bit_planes(image_path):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    bit_planes = []

    for i in range(8):
        bit_plane = (source_image >> i) & 1
        bit_plane = (bit_plane * 255).astype(np.uint8)
        bit_planes.append(bit_plane)

    for i, plane in enumerate(bit_planes):
        cv2.imshow(f"The bit plane of the {i + 1} row", plane)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


extract_bit_planes("AlbertEinstein-modified.png")
extract_bit_planes("AlbertEinstein-message.png")

def replace_first_bit_plane(image_path, new_bit_plane_path, output_path):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    new_bit_plane_image = cv2.imread(new_bit_plane_path, cv2.IMREAD_GRAYSCALE)
    new_bit_plane_image = cv2.resize(new_bit_plane_image, (source_image.shape[1], source_image.shape[0]))
    new_bit_plane_image = (new_bit_plane_image > 127).astype(np.uint8)

    modified_image = (source_image & 0xFE) | new_bit_plane_image

    cv2.imwrite(output_path, modified_image)


replace_first_bit_plane("AlbertEinstein-modified.png", "Message.png", "AlbertEinstein-message.png")
