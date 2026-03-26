import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter, median_filter

image = np.array([
    [[255, 0, 255], [128, 128, 0], [0, 255, 0]],
    [[250, 200, 200], [250, 255, 0], [200, 200, 200]],
    [[20, 200, 250], [255, 20, 20], [75, 100, 150]]
], dtype=np.uint8)

print(f"Original image: {image}")

filtered_minimum = np.zeros((3, 3, 3), dtype=np.uint8)
filtered_maximum = np.zeros((3, 3, 3), dtype=np.uint8)
filtered_median = np.zeros((3, 3, 3), dtype=np.uint8)

for c in range(3):
    channel = image[:, :, c]
    filtered_minimum[:, :, c] = minimum_filter(channel, size=3)
    filtered_maximum[:, :, c] = maximum_filter(channel, size=3)
    filtered_median[:, :, c] = median_filter(channel, size=3)

center_pixel_minimum = filtered_minimum[1, 1]
center_pixel_maximum = filtered_maximum[1, 1]
center_pixel_median = filtered_median[1, 1]

print(f"Value of middle pixel for minimal filter is {center_pixel_minimum}")
print(f"Value of middle pixel for maximal filter is {center_pixel_maximum}")
print(f"Value of middle pixel for median filter is {center_pixel_median}")
