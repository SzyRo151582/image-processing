import cv2
import numpy as np
import matplotlib.pyplot as plt

# Program applies each mask to the image, one after another
# All Kirsch's masks
def kirsch_kernels():
    kernels = [np.array([[5, 5, 5],
                         [-3, 0, -3],
                         [-3, -3, -3]]), np.array([[5, 5, -3],
                                                   [5, 0, -3],
                                                   [-3, -3, -3]]), np.array([[5, -3, -3],
                                                                           [5, 0, -3],
                                                                           [5, -3, -3]]), np.array([[-3, -3, -3],
                                                                                                    [5, 0, -3],
                                                                                                    [5, -3, -3]]),
               np.array([[-3, -3, -3],
                         [-3, 0, -3],
                         [5, 5, -3]]), np.array([[-3, -3, -3],
                                                 [-3, 0, -3],
                                                 [-3, 5, 5]]), np.array([[-3, -3, -3],
                                                                         [-3, 0, 5],
                                                                         [-3, -3, 5]]), np.array([[-3, -3, 5],
                                                                                                  [-3, 0, 5],
                                                                                                  [-3, -3, -3]])]

    return kernels


def kirsch_edge_detection(image_path):
    source_image = cv2.imread(image_path)
    gray_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)

    kernels = kirsch_kernels()
    edge_images = []

    for kernel in kernels:
        edge = cv2.filter2D(gray_image, -1, kernel)
        edge_images.append(edge)

    kirsch_edge = np.max(edge_images, axis=0)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original image")
    plt.imshow(source_image)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Kirsch's edges")
    plt.imshow(kirsch_edge, cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

path = "Escher.png"
kirsch_edge_detection(path)
