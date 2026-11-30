"""
Program 19: Extract Text from an Image using OCR with Tesseract
Sample Image: images/ocr_text.png
"""

import os
import shutil
import cv2
import matplotlib.pyplot as plt
import pytesseract


def configure_tesseract() -> bool:
    """Locate the Tesseract executable on PATH or common Windows install directories."""
    if shutil.which("tesseract"):
        return True
    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for path in common_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return True
    return False


def extract_text_ocr(preprocessed_img) -> tuple[str, str]:
    """Extract text using Tesseract OCR, falling back to RapidOCR if tesseract.exe is missing."""
    if configure_tesseract():
        text = pytesseract.image_to_string(preprocessed_img, config="--psm 6")
        return text.strip(), "Tesseract OCR"

    from rapidocr_onnxruntime import RapidOCR

    ocr_engine = RapidOCR()
    result, _ = ocr_engine(preprocessed_img)
    lines = [item[1] for item in result] if result else []
    print(
        "Note: 'tesseract.exe' was not found on PATH; used RapidOCR fallback.\n"
        "Install Tesseract-OCR to run pytesseract natively."
    )
    return "\n".join(lines), "RapidOCR (Tesseract binary not installed)"


def main():
    os.makedirs("outputs", exist_ok=True)
    image_path = os.path.join("images", "ocr_text.png")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    # Preprocess image for clean OCR: grayscale + Otsu binarization
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    extracted_text, engine_name = extract_text_ocr(thresh)
    print(f"OCR Engine: {engine_name}")
    print("Extracted Text:\n" + "-" * 40)
    print(extracted_text)
    print("-" * 40)

    with open(os.path.join("outputs", "19_extracted_text.txt"), "w", encoding="utf-8") as f:
        f.write(extracted_text + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input Text Image")
    axes[0].axis("off")

    axes[1].imshow(thresh, cmap="gray")
    axes[1].set_title(f"Preprocessed + Extracted ({engine_name})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "19_ocr_tesseract.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
