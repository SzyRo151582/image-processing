import numpy as np
import cv2


def calculate_output_image(image_path1, image_path2):
    first_image = cv2.imread(image_path1, cv2.IMREAD_GRAYSCALE)
    second_image = cv2.imread(image_path2, cv2.IMREAD_GRAYSCALE)

    if first_image.shape != second_image.shape:
        raise ValueError("Images must have the same width and height.")

    first_array = np.asarray(first_image, dtype=np.float32)
    second_array = np.asarray(second_image, dtype=np.float32)

    result = np.sqrt(np.square(first_array) + np.square(second_array))
    result = np.clip(result, 0, 255).astype(np.uint8)

    return result


first_path = "EscherHorizontal.png"
second_path = "EscherVertical.png"
new_image = calculate_output_image(first_path, second_path)
cv2.imshow("Output image", new_image)
cv2.waitKey(0)
