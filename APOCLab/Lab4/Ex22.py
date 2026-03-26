# import numpy as np
import cv2


def create_sharp_image(image_path1, image_path2):
    input_image = cv2.imread(image_path1, cv2.IMREAD_GRAYSCALE)
    blurred_image = cv2.imread(image_path2, cv2.IMREAD_GRAYSCALE)

    if input_image.shape != blurred_image.shape:
        raise ValueError("Images must have the same shape.")

    unsharp_mask = cv2.subtract(input_image, blurred_image)
    cv2.imshow("Unsharp mask", unsharp_mask)
    cv2.imwrite("Unsharp_mask_rhino.png", unsharp_mask)

    result = cv2.add(unsharp_mask, input_image)

    return result


first_path = "rhino.png"
second_path = "smoothrhino.png"
new_image = create_sharp_image(first_path, second_path)
cv2.imshow("Sharpened image", new_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
