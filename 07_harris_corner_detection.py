"""
Program 7: Corner Detection using Harris Corner Detection
Sample Image: images/cat.jpg
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "cat.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_float = np.float32(gray)

    # Apply Harris Corner Detector (blockSize=2, ksize=3, k=0.04)
    dst = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)

    # Dilate corner response to make detected corners more visible
    dst_dilated = cv2.dilate(dst, None)

    # Mark corners above 1% of max response in red (BGR: 0, 0, 255)
    result = img_bgr.copy()
    threshold = 0.01 * dst_dilated.max()
    corner_mask = dst_dilated > threshold
    result[corner_mask] = [0, 0, 255]

    print(f"Detected corner pixels: {int(np.sum(corner_mask))}")

    cv2.imwrite(os.path.join("outputs", "07_cat_harris_corners.jpg"), result)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image (Cat)")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Harris Corner Detection")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "07_harris_corner_detection.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
