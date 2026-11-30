"""
Program 20: Detect Moving Objects in a Video using Dense Optical Flow
Sample Video: images/moving_animals.avi
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    video_path = os.path.join("images", "moving_animals.avi")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video at {video_path}")

    ret, prev_frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read the first frame of the video.")

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    h, w = prev_gray.shape

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out_video_path = os.path.join("outputs", "20_moving_objects_detected.avi")
    writer = cv2.VideoWriter(out_video_path, fourcc, 20.0, (w, h))

    hsv_template = np.zeros_like(prev_frame)
    hsv_template[..., 1] = 255

    sample_orig = None
    sample_flow_bgr = None
    sample_detected = None
    frame_idx = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Compute Farneback Dense Optical Flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Visualize flow in HSV color space
        hsv = hsv_template.copy()
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Threshold flow magnitude to locate moving regions and draw bounding boxes
        motion_mask = (magnitude > 2.0).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detected_frame = frame.copy()
        for cnt in contours:
            if cv2.contourArea(cnt) > 600:
                x, y, bw, bh = cv2.boundingRect(cnt)
                cv2.rectangle(detected_frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                cv2.putText(
                    detected_frame,
                    "Moving Object",
                    (x, max(20, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

        writer.write(detected_frame)

        if frame_idx == 25:
            sample_orig = frame.copy()
            sample_flow_bgr = flow_bgr.copy()
            sample_detected = detected_frame.copy()

        prev_gray = gray
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Processed {frame_idx} frames; output video saved to {out_video_path}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(sample_orig, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Video Frame (t=25)")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(sample_flow_bgr, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Dense Optical Flow (Farneback)")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(sample_detected, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Detected Moving Objects")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "20_moving_objects_video.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
