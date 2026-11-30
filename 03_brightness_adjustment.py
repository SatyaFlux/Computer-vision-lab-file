"""
Program 3: Increase and Decrease the Brightness of an Image
Sample Image: images/horse.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def adjust_brightness(image, beta: int):
    """Adjust image brightness using cv2.convertScaleAbs (g = alpha*f + beta)."""
    return cv2.convertScaleAbs(image, alpha=1.0, beta=beta)


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "horse.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    bright_img = adjust_brightness(img_bgr, beta=60)
    dark_img = adjust_brightness(img_bgr, beta=-60)

    cv2.imwrite(os.path.join("outputs", "03_horse_bright.jpg"), bright_img)
    cv2.imwrite(os.path.join("outputs", "03_horse_dark.jpg"), dark_img)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        ("Decreased Brightness (-60)", dark_img),
        ("Original Image (Horse)", img_bgr),
        ("Increased Brightness (+60)", bright_img),
    ]

    for ax, (title, img) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "03_brightness_adjustment.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
