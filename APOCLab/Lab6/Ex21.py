import cv2


def object_segmentation(image_path, struct_path):
    source_image = cv2.imread(image_path, 0)

    struct_image = cv2.imread(struct_path, 0)
    struct_image = cv2.resize(struct_image, (15, 15))

    _, threshold_image = cv2.threshold(source_image, 127, 255, cv2.THRESH_BINARY)
    _, struct_kernel = cv2.threshold(struct_image, 127, 255, cv2.THRESH_BINARY_INV)

    eroded_image = cv2.erode(threshold_image, struct_kernel, iterations=1)
    dilated_image = cv2.dilate(eroded_image, struct_kernel, iterations=5)

    return threshold_image, eroded_image, dilated_image


source_path = "hundredYears.png"
object_path = "One.png"

results = object_segmentation(source_path, object_path)
cv2.imshow("Image after thresholding", results[0])
cv2.imshow("Image after erosion", results[1])
cv2.imshow("Image after expansion joint", results[2])
cv2.waitKey(0)
