"""
Program 4: Apply Gaussian Blur to an Image
Sample Image: images/cat.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "cat.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Apply Gaussian Blur with two different kernel sizes
    blur_mild = cv2.GaussianBlur(img_bgr, (7, 7), sigmaX=1.5)
    blur_strong = cv2.GaussianBlur(img_bgr, (21, 21), sigmaX=5.0)

    cv2.imwrite(os.path.join("outputs", "04_cat_gaussian_blur.jpg"), blur_strong)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        ("Original Image (Cat)", img_bgr),
        ("Gaussian Blur (7x7, sigma=1.5)", blur_mild),
        ("Gaussian Blur (21x21, sigma=5.0)", blur_strong),
    ]

    for ax, (title, img) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "04_gaussian_blur.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
