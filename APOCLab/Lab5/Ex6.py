import numpy as np
import cv2


def eliminate_isolated_points(source_path, condition):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
    image_float = source_image.astype(np.float32)

    output_image = image_float.copy()
    for i in range(1, image_float.shape[0] - 1):
        for j in range(1, image_float.shape[1] - 1):
            neighborhood = image_float[i - 1:i + 2, j - 1:j + 2].copy()
            center_pixel = neighborhood[1, 1]

            neighbors = np.delete(neighborhood.flatten(), 4)
            mean_neighbors = np.mean(neighbors)

            if abs(center_pixel - mean_neighbors) >= condition:
                output_image[i, j] = mean_neighbors

    return np.clip(output_image, 0, 255).astype(np.uint8)


def filter_using_median(source_path):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
    filtered_image = cv2.medianBlur(source_image, 3)

    cv2.imshow("Filtering with median filter", filtered_image)
    cv2.waitKey(0)


def mid_range_filter(source_path, kernel_size=3):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)

    padding = kernel_size // 2
    padded_image = cv2.copyMakeBorder(source_image, padding, padding, padding, padding, cv2.BORDER_REFLECT)

    filtered_image = np.zeros_like(source_image)
    for i in range(padding, padded_image.shape[0] - padding):
        for j in range(padding, padded_image.shape[1] - padding):
            window = padded_image[i - padding:i + padding + 1, j - padding:j + padding + 1]
            minimal_value = np.min(window)
            maximal_value = np.max(window)
            mid_range = (minimal_value + maximal_value) // 2
            filtered_image[i - padding, j - padding] = mid_range

    return filtered_image


def k_trimmed_mean_filter(source_path, mask_size=3, k=2):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)

    total_elements = mask_size * mask_size
    if 2 * k >= total_elements:
        raise ValueError(f"Too bog k={k} for mask {mask_size}x{mask_size}. Maximal k is {(total_elements - 1) // 2}.")

    if len(source_image.shape) == 3:
        source_image = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)

    padding = mask_size // 2
    padded_image = cv2.copyMakeBorder(source_image, padding, padding, padding, padding, cv2.BORDER_REFLECT)
    filtered_image = np.zeros_like(source_image)

    for i in range(source_image.shape[0]):
        for j in range(source_image.shape[1]):
            region = padded_image[i:i + mask_size, j:j + mask_size].flatten()
            sorted_values = np.sort(region)
            trimmed_values = sorted_values[k:-k]
            filtered_image[i, j] = np.mean(trimmed_values)

    return filtered_image.astype(np.uint8)


def knn_denoise_gray(source_path, k=6):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)

    padded_image = cv2.copyMakeBorder(source_image, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    output = np.zeros_like(source_image)

    for y in range(1, padded_image.shape[0] - 1):
        for x in range(1, padded_image.shape[1] - 1):
            neighborhood = padded_image[y - 1:y + 2, x - 1:x + 2].flatten()
            center_pixel = padded_image[y, x]

            distances = [abs(int(center_pixel) - int(pixel)) for pixel in neighborhood]

            k_nearest = np.array(neighborhood)[np.argsort(distances)[:k]]

            output[y - 1, x - 1] = np.mean(k_nearest)

    return output.astype(np.uint8)


def snn_filter(source_path, ksize=3):
    source_image = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)

    padding = ksize // 2
    padded_image = cv2.copyMakeBorder(source_image, padding, padding, padding, padding, cv2.BORDER_REFLECT)
    output_image = np.zeros_like(source_image)

    image_height, image_width = source_image.shape

    for y in range(image_height):
        for x in range(image_width):
            window = padded_image[y:y + ksize, x:x + ksize].flatten()
            center = padded_image[y + padding, x + padding]

            differences = []
            for i in range(len(window) // 2):
                pair_values1 = window[i]
                pair_values2 = window[-i - 1]
                difference = abs(int(pair_values1) - int(center)) + abs(int(pair_values2) - int(center))
                differences.append(((pair_values1 + pair_values2) // 2, difference))

            differences.sort(key=lambda x: x[1])
            best_value = differences[0][0]
            output_image[y, x] = best_value

    return output_image.astype(np.uint8)


path = "Jellyfish.png"
jellyfishA = eliminate_isolated_points(path, 10)
cv2.imshow("Isolated point elimination", jellyfishA)
cv2.waitKey(0)
filter_using_median(path)

jellyfishC = mid_range_filter(path)
cv2.imshow("Filtering using midrange filter", jellyfishC)
cv2.waitKey(0)

jellyfishD = k_trimmed_mean_filter(path)
cv2.imshow("Filtering using truncated mean", jellyfishD)
cv2.waitKey(0)

jellyfishE = knn_denoise_gray(path)
cv2.imshow("Filtering using k-nearest neighbor filtering", jellyfishE)
cv2.waitKey(0)

jellyfishF = snn_filter(path)
cv2.imshow("Filtering using symmetric nearest neighbor filter", jellyfishF)
cv2.waitKey(0)
