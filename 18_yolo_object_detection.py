"""
Program 18: Object Detection in an Image using the YOLO Model
Sample Image: images/animals_collage.jpg (Dog, Cat, Horse, Cow)
"""

import os
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "animals_collage.jpg")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Load local weights if present, otherwise let Ultralytics resolve/download yolov8n.pt
    local_weights = os.path.join("models", "yolov8n.pt")
    weights_path = local_weights if os.path.exists(local_weights) else "yolov8n.pt"
    model = YOLO(weights_path)

    # Run YOLO object detection
    results = model.predict(source=img_bgr, conf=0.25, verbose=False)
    result = results[0]

    annotated_bgr = result.plot()
    print(f"Detected {len(result.boxes)} objects:")
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        print(f"  - {label}: {conf:.2f}")

    cv2.imwrite(os.path.join("outputs", "18_yolo_detected.jpg"), annotated_bgr)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Collage (Dog, Cat, Horse, Cow)")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[1].set_title("YOLO Object Detection")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "18_yolo_object_detection.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
