import cv2
import numpy as np


def create_hesse_matrix(image_gxx, image_gxy, image_gyy):
    image_gxx = image_gxx.astype(np.float32)
    image_gxy = image_gxy.astype(np.float32)
    image_gyy = image_gyy.astype(np.float32)

    hesse_matrix = (
                1 / 2 * (image_gxx + image_gyy) - 1 / 4 * (np.sqrt((image_gxx + image_gyy) ** 2) + 4 * image_gxy ** 2))

    return hesse_matrix.astype(np.uint8)


G_xx = cv2.imread("shellxx.png", cv2.IMREAD_GRAYSCALE)
G_xy = cv2.imread("shellxy.png", cv2.IMREAD_GRAYSCALE)
G_yy = cv2.imread("shellyy.png", cv2.IMREAD_GRAYSCALE)

result = create_hesse_matrix(G_xx, G_xy, G_yy)
cv2.imshow("Eigenvalue K1", result)
cv2.imwrite("shellK1.png", result)
cv2.waitKey(0)


def theta_angle(image1, image2):
    image1 = image1.astype(np.float32)
    image2 = image2.astype(np.float32)

    angle = np.arctan2(image1, image2)
    angle_degree = np.degrees(angle)
    angle_degree = (angle_degree + 360) % 360

    angle_image = cv2.normalize(angle_degree, None, 0, 255, cv2.NORM_MINMAX)
    angle_image = angle_image.astype(np.uint8)

    cv2.imshow("Theta angle", angle)
    cv2.imwrite("shell_angles.png", angle_image)
    cv2.waitKey()


theta_angle(G_xy, cv2.subtract(result, G_xx))
