"""
Program 10: Low-Pass and High-Pass Filtering using Fourier Transform
Sample Image: images/horse.jpg
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def apply_frequency_filter(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a frequency-domain mask via 2D FFT and return reconstructed uint8 image."""
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)

    filtered_shift = f_shift * mask
    f_ishift = np.fft.ifftshift(filtered_shift)
    reconstructed = np.abs(np.fft.ifft2(f_ishift))

    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
    return reconstructed


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "horse.jpg")

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2

    # Compute magnitude spectrum for visualization
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

    # Create circular Low-Pass Filter (LPF) and High-Pass Filter (HPF) masks
    y, x = np.ogrid[:rows, :cols]
    distance_sq = (y - crow) ** 2 + (x - ccol) ** 2
    radius = 40

    lpf_mask = (distance_sq <= radius ** 2).astype(np.float32)
    hpf_mask = 1.0 - lpf_mask

    lpf_img = apply_frequency_filter(gray, lpf_mask)
    hpf_img = apply_frequency_filter(gray, hpf_mask)

    cv2.imwrite(os.path.join("outputs", "10_horse_lpf.jpg"), lpf_img)
    cv2.imwrite(os.path.join("outputs", "10_horse_hpf.jpg"), hpf_img)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("Original Grayscale (Horse)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(magnitude_spectrum, cmap="gray")
    axes[0, 1].set_title("FFT Magnitude Spectrum")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(lpf_img, cmap="gray")
    axes[1, 0].set_title(f"Low-Pass Filter (R={radius})")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(hpf_img, cmap="gray")
    axes[1, 1].set_title(f"High-Pass Filter (R={radius})")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "10_fourier_low_high_pass.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
