"""
Program 2: Resize an Image and Rotate It by 90 Degrees
Sample Image: images/elephant.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "elephant.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Resize the image to fixed dimensions (width=400, height=300)
    resized_bgr = cv2.resize(img_bgr, (400, 300), interpolation=cv2.INTER_AREA)

    # Rotate the resized image by 90 degrees clockwise
    rotated_90_cw = cv2.rotate(resized_bgr, cv2.ROTATE_90_CLOCKWISE)

    # Also rotate by 90 degrees counter-clockwise for comparison
    rotated_90_ccw = cv2.rotate(resized_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

    print(f"Original Shape: {img_bgr.shape}")
    print(f"Resized Shape:  {resized_bgr.shape}")
    print(f"Rotated 90 CW:  {rotated_90_cw.shape}")

    cv2.imwrite(os.path.join("outputs", "02_elephant_resized.jpg"), resized_bgr)
    cv2.imwrite(os.path.join("outputs", "02_elephant_rotated_90.jpg"), rotated_90_cw)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    titles = [
        "Original (Elephant)",
        "Resized (400x300)",
        "Rotated 90° CW",
        "Rotated 90° CCW",
    ]
    images = [img_bgr, resized_bgr, rotated_90_cw, rotated_90_ccw]

    for ax, title, img in zip(axes, titles, images):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "02_resize_and_rotate.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
