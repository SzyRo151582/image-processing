import cv2
import matplotlib.pyplot as plt
import random
from skimage.feature import graycomatrix, graycoprops


def create_co_occurrence_matrix(image_path, distances, angles):
    source_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if source_image is None:
        raise ValueError("Can not load the image. Check the file path.")

    height, width = source_image.shape

    if height < 50 or width < 50:
        raise ValueError("Image is too small to choose 50x50 fragment.")

    patches = []
    coordinates = []
    for _ in range(3):
        x = random.randint(0, width - 50)
        y = random.randint(0, height - 50)
        patch = source_image[y:y + 50, x:x + 50]
        patches.append(patch)
        coordinates.append((x, y))

    plt.figure(figsize=(12, 12))

    for i, patch in enumerate(patches):
        glcm = graycomatrix(
            patch,
            distances=distances,
            angles=angles,
            levels=256,
            symmetric=True,
            normed=True
        )
        glcm_matrix_first = glcm[:, :, 0, 0]
        glcm_matrix_second = glcm[:, :, 1, 1]

        energy = graycoprops(glcm, "energy")[0, 0]
        contrast = graycoprops(glcm, "contrast")[0, 0]
        # entropy = graycoprops(glcm, "entropy")[0, 0]
        homogeneity = graycoprops(glcm, "homogeneity")[0, 0]

        plt.subplot(3, 3, i * 3 + 1)
        plt.imshow(patch, cmap="gray")
        plt.title(f"Fragment {i + 1} (x={coordinates[i][0]}, y={coordinates[i][1]})")
        plt.axis("off")

        plt.subplot(3, 3, i * 3 + 2)
        plt.imshow(glcm_matrix_first, cmap="gray", interpolation="nearest")
        plt.title(f"Gray fragment matrix {i + 1}\n(d=1, θ=0°)")
        plt.colorbar()
        plt.axis("off")

        plt.subplot(3, 3, i * 3 + 3)
        plt.imshow(glcm_matrix_second, cmap="gray", interpolation="nearest")
        plt.title(f"Gray fragment matrix {i + 1}\n(d=1.41, θ=45°)")
        plt.colorbar()
        plt.axis("off")

        print(f"\nHaralick's attributes of texture for {i + 1} fragment:")
        print(f"Energy: {energy:.4f}")
        print(f"Contrast: {contrast:.4f}")
        # print(f"Entropy: {entropy:.4f}")
        print(f"Homogeneity: {homogeneity:.4f}")

    plt.tight_layout()
    plt.show()


path = "plate.png"
dist = [1, 1.41]
degrees = [0, 45]
create_co_occurrence_matrix(path, dist, degrees)
