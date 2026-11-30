"""
Program 8: Detect Human Face using Haar Cascade Classifier
Sample Image: images/face.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt
from skimage import data as skdata
from skimage.feature import Cascade


def detect_faces(img_bgr):
    """
    Detect faces using OpenCV Haar Cascade when available (OpenCV 4.x),
    or fall back to scikit-image's Viola-Jones Cascade classifier (OpenCV 5.0).
    Returns list of (x, y, w, h) bounding boxes.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Standard OpenCV Haar Cascade path (available in OpenCV 4.x)
    if hasattr(cv2, "CascadeClassifier"):
        cascade_candidates = [
            os.path.join("models", "haarcascade_frontalface_default.xml"),
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"),
        ]
        for xml_path in cascade_candidates:
            if os.path.exists(xml_path):
                face_cascade = cv2.CascadeClassifier(xml_path)
                if not face_cascade.empty():
                    faces = face_cascade.detectMultiScale(
                        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
                    )
                    return [tuple(map(int, box)) for box in faces]

    # Fallback for OpenCV 5.0 builds without cv2.CascadeClassifier
    trained_file = skdata.lbp_frontal_face_cascade_filename()
    detector = Cascade(trained_file)
    h, w = gray.shape
    min_dim = min(h, w)
    detections = detector.detect_multi_scale(
        img=gray,
        scale_factor=1.15,
        step_ratio=1.0,
        min_size=(max(40, min_dim // 8), max(40, min_dim // 8)),
        max_size=(int(min_dim * 0.85), int(min_dim * 0.85)),
    )
    raw_boxes = [(int(d["c"]), int(d["r"]), int(d["width"]), int(d["height"])) for d in detections]
    if len(raw_boxes) <= 1:
        return raw_boxes
    # Simple Non-Maximum Suppression to merge overlapping multi-scale boxes
    kept = []
    for box in sorted(raw_boxes, key=lambda b: b[2] * b[3], reverse=True):
        bx1, by1, bw, bh = box
        overlap = False
        for kx1, ky1, kw, kh in kept:
            ix = max(0, min(bx1 + bw, kx1 + kw) - max(bx1, kx1))
            iy = max(0, min(by1 + bh, ky1 + kh) - max(by1, ky1))
            inter = ix * iy
            union = bw * bh + kw * kh - inter
            if union > 0 and inter / union > 0.3:
                overlap = True
                break
        if not overlap:
            kept.append(box)
    return kept


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "face.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    faces = detect_faces(img_bgr)
    print(f"Number of faces detected: {len(faces)}")

    annotated = img_bgr.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(
            annotated,
            "Face",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

    cv2.imwrite(os.path.join("outputs", "08_face_detected.jpg"), annotated)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Face Detection ({len(faces)} found)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "08_haar_face_detection.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
