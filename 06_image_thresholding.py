"""
Program 6: Separate Object from Background using Image Thresholding
Sample Image: images/dog.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "dog.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. Simple Global Binary Thresholding
    _, thresh_binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    # 2. Otsu's Automatic Thresholding
    otsu_val, thresh_otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    print(f"Otsu's Optimal Threshold Value: {otsu_val:.2f}")

    # 3. Extract foreground object using the Otsu mask
    foreground = cv2.bitwise_and(img_bgr, img_bgr, mask=thresh_otsu)

    cv2.imwrite(os.path.join("outputs", "06_dog_otsu_mask.jpg"), thresh_otsu)
    cv2.imwrite(os.path.join("outputs", "06_dog_foreground.jpg"), foreground)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original (Dog)")
    axes[0].axis("off")

    axes[1].imshow(thresh_binary, cmap="gray")
    axes[1].set_title("Binary Threshold (127)")
    axes[1].axis("off")

    axes[2].imshow(thresh_otsu, cmap="gray")
    axes[2].set_title(f"Otsu Threshold ({otsu_val:.0f})")
    axes[2].axis("off")

    axes[3].imshow(cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB))
    axes[3].set_title("Separated Foreground")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "06_image_thresholding.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
