import matplotlib.pyplot as plt
import cv2
import numpy as np


def create_histogram(image_path):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    histogram = cv2.calcHist([source_image], [0], None, [256], [0, 256])
    cumulative_histogram = histogram.cumsum()
    cumulative_histogram = cumulative_histogram / cumulative_histogram.max()

    plt.figure()
    plt.title("Accumulated histogram")
    plt.xlabel("Grayscale")
    plt.ylabel("Accumulated value")
    plt.bar(range(256), cumulative_histogram.flatten(), width=1.0, color="blue", align="edge")
    plt.xlim([0, 256])
    plt.show()


path = "skull.png"
create_histogram(path)

def equalize_histogram(image_path, grey_values):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    equalized_image = cv2.equalizeHist(source_image)
    print("Grayscale values determined by user:")
    for value in grey_values:
        count = np.sum(equalized_image == value)
        print(f"Value: {value}, pixel count: {count}")

    plt.figure()
    plt.hist(equalized_image.ravel(), 256, [0, 256], color="blue", alpha=0.7)
    plt.title("Histogram after alignment")
    plt.show()

    return equalized_image

user_values = [10, 15, 20]
processed_image = equalize_histogram(path, user_values)
cv2.imshow("Output image", processed_image)
cv2.waitKey(0)

def hyperbolize_histogram(image_path, alpha, grey_values):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    source_image = source_image.astype(np.float32) / 255.0
    transformed_image = np.tanh(alpha * (source_image - 0.5)) + 0.5
    transformed_image = np.clip(transformed_image * 255, 0, 255).astype(np.uint8)

    print("Grayscale values determined by user:")
    for value in grey_values:
        count = np.sum(transformed_image == value)
        print(f"Value: {value}, pixel count: {count}")

    plt.figure()
    plt.hist(transformed_image.ravel(), 256, [0, 256], color="blue", alpha=0.7)
    plt.title("Histogram after hyperbole")
    plt.show()

    return transformed_image

hyperbolized_image = hyperbolize_histogram(path, -(1/3), user_values)
cv2.imshow("Output image", hyperbolized_image)
cv2.imwrite("HyperboleSkull.png", hyperbolized_image)
cv2.waitKey(0)
