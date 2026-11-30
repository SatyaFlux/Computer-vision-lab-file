"""
Program 13: Object Boundary Detection using Contour Detection in OpenCV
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
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)

    # Detect edges and close small boundary gaps before finding contours
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter out tiny noise contours
    significant_contours = [c for c in contours if cv2.contourArea(c) > 200]
    contour_img = img_bgr.copy()
    cv2.drawContours(contour_img, significant_contours, -1, (0, 255, 0), 3)

    print(f"Total contours found: {len(contours)}")
    print(f"Significant contours (area > 200): {len(significant_contours)}")

    cv2.imwrite(os.path.join("outputs", "13_cow_contours.jpg"), contour_img)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image (Cow)")
    axes[0].axis("off")

    axes[1].imshow(closed, cmap="gray")
    axes[1].set_title("Edge + Morphological Close")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Detected Contours")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "13_contour_detection.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
