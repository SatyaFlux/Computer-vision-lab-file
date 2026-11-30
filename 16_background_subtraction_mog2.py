"""
Program 16: Background Subtraction using BackgroundSubtractorMOG2
Sample Video: images/moving_animals.avi
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    video_path = os.path.join("images", "moving_animals.avi")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video at {video_path}")

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=50, varThreshold=40, detectShadows=True
    )

    sample_frame = None
    sample_mask = None
    sample_fg = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg_mask = bg_subtractor.apply(frame)

        # Keep a mid-video frame once the background model has stabilized
        if frame_idx == 35:
            # Remove shadow pixels (gray=127) leaving only strong foreground (255)
            _, clean_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
            sample_frame = frame.copy()
            sample_mask = clean_mask.copy()
            sample_fg = cv2.bitwise_and(frame, frame, mask=clean_mask)

        frame_idx += 1

    cap.release()
    print(f"Processed {frame_idx} video frames with MOG2.")

    if sample_frame is None:
        raise RuntimeError("Video had fewer frames than expected.")

    cv2.imwrite(os.path.join("outputs", "16_mog2_mask.jpg"), sample_mask)
    cv2.imwrite(os.path.join("outputs", "16_mog2_foreground.jpg"), sample_fg)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(sample_frame, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Video Frame (t=35)")
    axes[0].axis("off")

    axes[1].imshow(sample_mask, cmap="gray")
    axes[1].set_title("MOG2 Foreground Mask")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(sample_fg, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Extracted Moving Animals")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "16_background_subtraction_mog2.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
