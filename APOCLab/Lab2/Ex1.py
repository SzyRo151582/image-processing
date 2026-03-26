import cv2

def make_sampling_points(source_image, sampling_rate):
    image_width = source_image.shape[0]
    image_height = source_image.shape[1]

    for x in range(0, image_width, sampling_rate):
        for y in range(0, image_height, sampling_rate):
            cv2.circle(source_image, (x, y), 2, (255, 255, 255), -1)

    return source_image

fresnel = cv2.imread("fresnelTile.png")
rate = 50
fresnel_points = make_sampling_points(fresnel, rate)
cv2.imshow("Fresnel with sampling points", fresnel_points)
cv2.imwrite("FresnelTilePoints.png", fresnel_points)
cv2.waitKey(0)
