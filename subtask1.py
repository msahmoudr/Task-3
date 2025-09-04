import numpy as np
import matplotlib.pyplot as plt
import cv2


def convolve(image, kernel):

    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("Kernel must have odd dimensions")


    kernel = np.flipud(np.fliplr(kernel))

    img_h, img_w = image.shape
    kernel_h, kernel_w = kernel.shape


    pad_h = kernel_h // 2
    pad_w = kernel_w // 2


    padded_image = np.zeros((img_h + 2 * pad_h, img_w + 2 * pad_w))
    padded_image[pad_h:pad_h + img_h, pad_w:pad_w + img_w] = image

    output = np.zeros_like(image)

    for y in range(img_h):
        for x in range(img_w):
            roi = padded_image[y:y + kernel_h, x:x + kernel_w]
            output[y, x] = np.sum(roi * kernel)

    return output


img = cv2.imread('image.png', cv2.IMREAD_GRAYSCALE)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))

axes[0, 0].imshow(img, cmap='gray')
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

box_kernel = np.ones((5, 5)) / 25
box_filtered = convolve(img, box_kernel)
axes[0, 1].imshow(box_filtered, cmap='gray')
axes[0, 1].set_title('Box Filter')
axes[0, 1].axis('off')

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
sobel_x_filtered = convolve(img, sobel_x)
axes[1, 0].imshow(sobel_x_filtered, cmap='gray')
axes[1, 0].set_title('Horizontal Sobel Filter')
axes[1, 0].axis('off')

sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
sobel_y_filtered = convolve(img, sobel_y)
axes[1, 1].imshow(sobel_y_filtered, cmap='gray')
axes[1, 1].set_title('Vertical Sobel Filter')
axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('convolution_results.png')
plt.show()


def gaussian_kernel(size=5, sigma=1.0):
    """Generate a Gaussian kernel"""
    ax = np.linspace(-(size - 1) / 2, (size - 1) / 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (xx ** 2 + yy ** 2) / sigma ** 2)
    return kernel / np.sum(kernel)


def median_filter(image, size=3):
    if size % 2 == 0:
        raise ValueError("Size must be odd")

    pad = size // 2
    padded_image = np.pad(image, pad, mode='edge')
    output = np.zeros_like(image)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            roi = padded_image[y:y + size, x:x + size]
            output[y, x] = np.median(roi)

    return output


gaussian_kernel_5x5 = gaussian_kernel(5, 1.0)
gaussian_filtered = convolve(img, gaussian_kernel_5x5)

median_filtered = median_filter(img, 3)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(gaussian_filtered, cmap='gray')
axes[0].set_title('Gaussian Filter')
axes[0].axis('off')

axes[1].imshow(median_filtered, cmap='gray')
axes[1].set_title('Median Filter')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('bonus_filters.png')
plt.show()