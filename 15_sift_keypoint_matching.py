"""
Program 15: Detect and Match Keypoints between Two Images using SIFT
Sample Images: images/cat.jpg and images/animals_collage.jpg
"""

import os
import cv2
import matplotlib.pyplot as plt


def main():
    os.makedirs("outputs", exist_ok=True)
    img1_path = os.path.join("images", "cat.jpg")
    img2_path = os.path.join("images", "animals_collage.jpg")

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Could not read input images for SIFT matching.")

    # Resize query image for balanced side-by-side matching display
    img1_resized = cv2.resize(img1, (400, 300), interpolation=cv2.INTER_AREA)
    gray1 = cv2.cvtColor(img1_resized, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Create SIFT detector and compute keypoints + descriptors
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # Match descriptors using k-NN BFMatcher + Lowe's ratio test
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in knn_matches:
        if m.distance < 0.70 * n.distance:
            good_matches.append(m)

    good_matches = sorted(good_matches, key=lambda x: x.distance)
    top_matches = good_matches[:40]

    matched_img = cv2.drawMatches(
        img1_resized,
        kp1,
        img2,
        kp2,
        top_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    print(f"Keypoints in Cat image:     {len(kp1)}")
    print(f"Keypoints in Collage image: {len(kp2)}")
    print(f"Good SIFT matches found:    {len(good_matches)}")

    cv2.imwrite(os.path.join("outputs", "15_sift_matches.jpg"), matched_img)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"SIFT Keypoint Matching (Cat -> Animals Collage, {len(good_matches)} matches)")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "15_sift_keypoint_matching.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
