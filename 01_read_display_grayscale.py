"""
Program 1: Read, Display an Image, and Convert to Grayscale
Sample Image: images/dog.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "dog.jpg")

    # Read the image in BGR format
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Convert BGR to RGB for matplotlib display
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Convert BGR to Grayscale
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    print(f"Original Image Shape (H, W, C): {img_bgr.shape}")
    print(f"Grayscale Image Shape (H, W):   {img_gray.shape}")

    # Save grayscale image
    cv2.imwrite(os.path.join("outputs", "01_dog_grayscale.jpg"), img_gray)

    # Display Original and Grayscale images
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original Image (Dog)")
    axes[0].axis("off")

    axes[1].imshow(img_gray, cmap="gray")
    axes[1].set_title("Grayscale Image (Dog)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "01_read_display_grayscale.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
