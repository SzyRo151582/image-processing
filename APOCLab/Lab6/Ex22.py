import cv2
import numpy as np


def preprocess_image(image_path, is_template):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if is_template:
        _, threshold_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    else:
        _, threshold_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    return threshold_image


def hit_or_miss_detection(source_image, template):
    result = cv2.morphologyEx(source_image, cv2.MORPH_HITMISS, template)

    return result


def draw_detections(original_image_path, detection_map, template_shape):
    original_image = cv2.imread(original_image_path)
    height, width = template_shape

    positions = np.argwhere(detection_map == 255)

    for (y, x) in positions:
        top_left = (x - width // 2, y - height // 2)
        bottom_right = (x + width // 2, y + height // 2)
        cv2.rectangle(original_image, top_left, bottom_right, (0, 0, 255), 2)

    return original_image


if __name__ == "__main__":
    main_image_path = "searchingforones.png"
    template_path = "One.png"

    main_threshold = preprocess_image(main_image_path, False)
    template_threshold = preprocess_image(template_path, True)

    detection = hit_or_miss_detection(main_threshold, template_threshold)
    result_image = draw_detections(main_image_path, detection, template_threshold.shape)

    cv2.imshow("Image after thresholding", main_threshold)
    cv2.imshow("Founded elements", detection)
    cv2.imshow("Output image", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
