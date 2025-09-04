import numpy as np
import matplotlib.pyplot as plt
import cv2

img = cv2.imread('shapes.jpg')
out = img.copy()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

blue_mask = (out[:, :, 0] > 100) & (out[:, :, 1] < 100) & (out[:, :, 2] < 100)


red_mask = (out[:, :, 2] > 100) & (out[:, :, 0] < 100) & (out[:, :, 1] < 100)


black_mask = (out[:, :, 0] < 50) & (out[:, :, 1] < 50) & (out[:, :, 2] < 50)


out[blue_mask] = [0, 0, 0]

# 2. Change red to blue
out[red_mask] = [255, 0, 0]

# 3. Change black to red
out[black_mask] = [0, 0, 255]

out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(img_rgb)
axes[0].set_title('Original Image')
axes[0].axis('off')

axes[1].imshow(out_rgb)
axes[1].set_title('Processed Image')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('color_transformation.png')
plt.show()