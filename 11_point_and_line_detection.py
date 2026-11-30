"""
Program 11: Point and Line Detection in an Image
Sample Image: images/horse.jpg
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "horse.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Point Detection using classic 3x3 Laplacian-style point mask
    point_kernel = np.array(
        [[-1, -1, -1],
         [-1,  8, -1],
         [-1, -1, -1]], dtype=np.float32
    )
    point_response = np.abs(cv2.filter2D(gray.astype(np.float32), -1, point_kernel))
    point_thresh = 0.35 * point_response.max()
    _, points_binary = cv2.threshold(point_response, point_thresh, 255, cv2.THRESH_BINARY)
    points_binary = points_binary.astype(np.uint8)

    # Overlay detected salient points (Shi-Tomasi corners for clean visualization)
    point_vis = img_bgr.copy()
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=150, qualityLevel=0.02, minDistance=15)
    if corners is not None:
        for pt in corners:
            x, y = np.int32(pt.ravel())
            cv2.circle(point_vis, (x, y), 4, (0, 0, 255), -1)

    # 2. Line Detection using Canny edges + Probabilistic Hough Line Transform
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 60, 160)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180, threshold=60, minLineLength=40, maxLineGap=15
    )

    line_vis = img_bgr.copy()
    line_count = 0
    if lines is not None:
        line_count = len(lines)
        for line in lines:
            x1, y1, x2, y2 = np.asarray(line).reshape(-1)
            cv2.line(line_vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    print(f"Detected salient points: {0 if corners is None else len(corners)}")
    print(f"Detected Hough lines:    {line_count}")

    cv2.imwrite(os.path.join("outputs", "11_point_mask_response.jpg"), points_binary)
    cv2.imwrite(os.path.join("outputs", "11_lines_detected.jpg"), line_vis)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(points_binary, cmap="gray")
    axes[0].set_title("Point Mask Response")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(point_vis, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Detected Points (Horse)")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(line_vis, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Detected Lines (Hough)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "11_point_and_line_detection.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
