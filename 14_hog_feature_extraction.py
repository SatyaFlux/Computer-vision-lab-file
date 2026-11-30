"""
Program 14: Extract Histogram of Oriented Gradients (HOG) Features
Sample Image: images/horse.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "horse.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Standard resize for clear HOG cell/gradient visualization
    resized = cv2.resize(img_bgr, (256, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Extract HOG descriptor vector and visualization image
    features, hog_image = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )

    # Rescale histogram intensity for clear display
    hog_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))

    print(f"Input image shape:    {gray.shape}")
    print(f"HOG feature vector:   {features.shape} (length={len(features)})")
    print(f"Sample HOG features:  {features[:10].round(4)}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Resized Image (Horse)")
    axes[0].axis("off")

    axes[1].imshow(hog_rescaled, cmap="gray")
    axes[1].set_title(f"HOG Visualization ({len(features)} features)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "14_hog_feature_extraction.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
