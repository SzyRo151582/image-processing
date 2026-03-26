import cv2
import numpy as np


def determine_directional_gradients(image_r, image_g, image_b):
    if image_r.shape != image_g.shape or image_r.shape != image_b.shape:
        raise ValueError("All images must have the same shape.")

    max_channel = np.maximum(np.maximum(image_r, image_g), image_b)

    output_rgb = cv2.merge([max_channel, max_channel, max_channel])

    cv2.imwrite("Ducks_max_norm.png", output_rgb)

    return output_rgb


R = cv2.imread("DoubleDuckHongkongGx(red).png", cv2.IMREAD_GRAYSCALE)
G = cv2.imread("DoubleDuckHongkongGx(green).png", cv2.IMREAD_GRAYSCALE)
B = cv2.imread("DoubleDuckHongkongGx(blue).png", cv2.IMREAD_GRAYSCALE)

result = determine_directional_gradients(R, G, B)
cv2.imshow("Directional gradient Gx", result)
cv2.waitKey(0)

R = cv2.imread("DoubleDuckHongkongGy(red).png", cv2.IMREAD_GRAYSCALE)
G = cv2.imread("DoubleDuckHongkongGy(green).png", cv2.IMREAD_GRAYSCALE)
B = cv2.imread("DoubleDuckHongkongGy(blue).png", cv2.IMREAD_GRAYSCALE)

result = determine_directional_gradients(R, G, B)
cv2.imshow("Directional gradient Gy", result)
cv2.waitKey(0)


def determine_gradient_value(image_gx, image_gy):
    if image_gx.shape != image_gy.shape:
        raise ValueError("Both images must have the same shape.")

    image_gx = image_gx.astype(np.float32)
    image_gy = image_gy.astype(np.float32)

    gradient_magnitude = np.sqrt(image_gx ** 2 + image_gy ** 2)
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
    gradient_magnitude = gradient_magnitude.astype(np.uint8)

    cv2.imwrite("Ducks_gradient.png", gradient_magnitude)

    return gradient_magnitude


Gx = cv2.imread("Ducks_max_norm_gx.png", cv2.IMREAD_GRAYSCALE)
Gy = cv2.imread("Ducks_max_norm_gy.png", cv2.IMREAD_GRAYSCALE)

result = determine_gradient_value(Gx, Gy)
cv2.imshow("Gradient value G", result)
cv2.waitKey(0)


def determine_angle_values(image_gx, image_gy):
    if image_gx.shape != image_gy.shape:
        raise ValueError("Both images must have the same shape.")

    image_gx = image_gx.astype(np.float32)
    image_gy = image_gy.astype(np.float32)

    angle = np.arctan2(image_gy, image_gx)
    angle_degree = np.degrees(angle)
    angle_degree = (angle_degree + 360) % 360

    angle_image = cv2.normalize(angle_degree, None, 0, 255, cv2.NORM_MINMAX)
    angle_image = angle_image.astype(np.uint8)

    cv2.imwrite("Ducks_angles.png", angle_image)

    # Assignment of the colors
    angles = (np.degrees(angle) + 360) % 180

    direction_map = np.zeros_like(angles, dtype=np.uint8)
    direction_map[(angles < 22.5) | (angles >= 157.5)] = 0
    direction_map[(angles >= 22.5) & (angles < 67.5)] = 45
    direction_map[(angles >= 67.5) & (angles < 112.5)] = 90
    direction_map[(angles >= 112.5) & (angles < 157.5)] = 135

    color_map = np.zeros((*direction_map.shape, 3), dtype=np.uint8)
    color_map[direction_map == 0] = [255, 255, 0]
    color_map[direction_map == 45] = [0, 255, 0]
    color_map[direction_map == 90] = [0, 0, 255]
    color_map[direction_map == 135] = [255, 0, 0]

    cv2.imwrite("Ducks_edges_directions.png", cv2.cvtColor(color_map, cv2.COLOR_RGB2BGR))

    angle_color_image = cv2.cvtColor(color_map, cv2.COLOR_RGB2BGR)

    return angle_image, angle_color_image


angle_image = determine_angle_values(Gx, Gy)[0]
cv2.imshow("Theta angle values", angle_image)
cv2.waitKey(0)


def non_maximum_suppression(magnitude_image, angle_image):
    height, width = magnitude_image.shape

    magnitude_image = magnitude_image.astype(np.float32)
    angle_image = angle_image.astype(np.float32)
    output_image = np.zeros((height, width), dtype=np.float32)

    angle_image = angle_image % 180

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            direction = angle_image[i, j]

            m = 255
            n = 255

            if (0 <= direction < 22.5) or (157.5 <= direction <= 180):
                m = magnitude_image[i, j + 1]
                n = magnitude_image[i, j - 1]
            elif 22.5 <= direction < 67.5:
                m = magnitude_image[i + 1, j - 1]
                n = magnitude_image[i - 1, j + 1]
            elif 67.5 <= direction < 112.5:
                m = magnitude_image[i + 1, j]
                n = magnitude_image[i - 1, j]
            elif 112.5 <= direction < 157.5:
                m = magnitude_image[i - 1, j - 1]
                n = magnitude_image[i + 1, j + 1]

            if magnitude_image[i, j] >= m and magnitude_image[i, j] >= n:
                output_image[i, j] = magnitude_image[i, j]
            else:
                output_image[i, j] = 0

    cv2.imwrite("Ducks_nms.png", output_image.astype(np.uint8))

    return  output_image.astype(np.uint8)


gradient = cv2.imread("Ducks_gradient.png", cv2.IMREAD_GRAYSCALE)
directions = cv2.imread("Ducks_edges_directions.png", cv2.IMREAD_GRAYSCALE)
nms_result = non_maximum_suppression(gradient, directions)
cv2.imshow("Non-Maximum-Suppression results", nms_result)
cv2.waitKey(0)

gradient = cv2.imread("muszlaK1.png", cv2.IMREAD_GRAYSCALE)
directions = cv2.imread("muszla_angles.png", cv2.IMREAD_GRAYSCALE)
nms_result = non_maximum_suppression(gradient, directions)
cv2.imshow("Non-Maximum-Suppression results", nms_result)
cv2.waitKey(0)


def hysteresis_thresholding(nms_image):
    high_threshold, _ = cv2.threshold(nms_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_threshold = 0.5 * high_threshold
    print(high_threshold, low_threshold)

    height, width = nms_image.shape

    strong = 255
    weak = 75
    strong_i, strong_j = np.where(nms_image >= high_threshold)
    weak_i, weak_j = np.where((nms_image >= low_threshold) & (nms_image < high_threshold))

    output_image = np.zeros((height, width), dtype=np.uint8)
    output_image[strong_i, strong_j] = strong
    output_image[weak_i, weak_j] = weak

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            if output_image[i, j] == weak:
                if np.any(output_image[i - 1:i + 2, j - 1:j + 2] == strong):
                    output_image[i, j] = strong
                else:
                    output_image[i, j] = 0

    return output_image


final_result = hysteresis_thresholding(nms_result)
cv2.imshow("Thresholding result with hysteresis", final_result)
cv2.waitKey(0)
