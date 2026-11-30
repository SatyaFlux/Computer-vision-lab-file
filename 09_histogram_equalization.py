"""
Program 9: Histogram Equalization on a Grayscale Image
Sample Image: images/elephant.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "elephant.jpg")

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Apply global histogram equalization
    equalized = cv2.equalizeHist(gray)

    cv2.imwrite(os.path.join("outputs", "09_elephant_equalized.jpg"), equalized)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("Original Grayscale (Elephant)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(equalized, cmap="gray")
    axes[0, 1].set_title("Histogram Equalized Image")
    axes[0, 1].axis("off")

    axes[1, 0].hist(gray.ravel(), bins=256, range=[0, 256], color="steelblue")
    axes[1, 0].set_title("Original Histogram")
    axes[1, 0].set_xlabel("Pixel Intensity")
    axes[1, 0].set_ylabel("Frequency")

    axes[1, 1].hist(equalized.ravel(), bins=256, range=[0, 256], color="darkorange")
    axes[1, 1].set_title("Equalized Histogram")
    axes[1, 1].set_xlabel("Pixel Intensity")
    axes[1, 1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "09_histogram_equalization.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
