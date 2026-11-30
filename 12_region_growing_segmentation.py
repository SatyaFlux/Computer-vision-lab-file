"""
Program 12: Image Segmentation using Region Growing
Sample Image: images/elephant.jpg
"""

import os
from collections import deque
import cv2
import numpy as np
import matplotlib.pyplot as plt


def region_growing(gray: np.ndarray, seed: tuple[int, int], threshold: float = 25.0) -> np.ndarray:
    """
    Perform 8-connected BFS Region Growing from a seed (row, col).
    A neighbor is added if its intensity is within `threshold` of the running region mean.
    """
    rows, cols = gray.shape
    segmented = np.zeros((rows, cols), dtype=np.uint8)
    visited = np.zeros((rows, cols), dtype=bool)

    sr, sc = seed
    queue = deque([(sr, sc)])
    visited[sr, sc] = True

    region_sum = float(gray[sr, sc])
    region_count = 1

    neighbors = [(-1, -1), (-1, 0), (-1, 1),
                 (0, -1),           (0, 1),
                 (1, -1),  (1, 0),  (1, 1)]

    while queue:
        r, c = queue.popleft()
        segmented[r, c] = 255
        region_mean = region_sum / region_count

        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                visited[nr, nc] = True
                val = float(gray[nr, nc])
                if abs(val - region_mean) <= threshold:
                    queue.append((nr, nc))
                    region_sum += val
                    region_count += 1

    return segmented


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "elephant.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Resize for fast segmentation and smooth slightly to reduce texture noise
    small_bgr = cv2.resize(img_bgr, (400, 300), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.0)

    # Place seed on the elephant's sunlit flank and grow region
    seed_point = (int(gray.shape[0] * 0.50), int(gray.shape[1] * 0.34))
    mask = region_growing(gray, seed=seed_point, threshold=34.0)

    extracted = cv2.bitwise_and(small_bgr, small_bgr, mask=mask)
    seed_vis = small_bgr.copy()
    cv2.circle(seed_vis, (seed_point[1], seed_point[0]), 6, (0, 0, 255), -1)

    print(f"Seed point (row, col): {seed_point}")
    print(f"Segmented pixels: {int(np.sum(mask > 0))} / {mask.size}")

    cv2.imwrite(os.path.join("outputs", "12_elephant_region_mask.jpg"), mask)
    cv2.imwrite(os.path.join("outputs", "12_elephant_segmented.jpg"), extracted)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(seed_vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original + Seed (Red Dot)")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Region Growing Mask")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(extracted, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Segmented Elephant Region")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "12_region_growing_segmentation.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
