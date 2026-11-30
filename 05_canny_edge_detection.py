"""
Program 5: Edge Detection using Canny Edge Detection
Sample Image: images/cow.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "cow.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

    # Apply Canny edge detector with lower and upper hysteresis thresholds
    edges = cv2.Canny(blurred, threshold1=80, threshold2=180)

    cv2.imwrite(os.path.join("outputs", "05_cow_canny_edges.jpg"), edges)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image (Cow)")
    axes[0].axis("off")

    axes[1].imshow(edges, cmap="gray")
    axes[1].set_title("Canny Edge Detection")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "05_canny_edge_detection.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
