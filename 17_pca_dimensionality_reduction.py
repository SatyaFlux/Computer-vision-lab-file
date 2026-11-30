"""
Program 17: Dimensionality Reduction of Image Data using Principal Component Analysis (PCA)
Sample Images: images/dog.jpg, elephant.jpg, horse.jpg, cat.jpg, cow.jpg
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def main():
    os.makedirs("outputs", exist_ok=True)

    # Part A: Reduce dimensionality of 16x16 patches of dog.jpg and reconstruct
    dog_gray = cv2.imread(os.path.join("images", "dog.jpg"), cv2.IMREAD_GRAYSCALE)
    if dog_gray is None:
        raise FileNotFoundError("Could not read images/dog.jpg")

    dog_resized = cv2.resize(dog_gray, (256, 256), interpolation=cv2.INTER_AREA)
    patch_size = 16
    patches = []
    for r in range(0, 256, patch_size):
        for c in range(0, 256, patch_size):
            patches.append(dog_resized[r : r + patch_size, c : c + patch_size].ravel())
    X_patches = np.array(patches, dtype=np.float32)  # (256, 256)

    n_components = 20
    pca_patch = PCA(n_components=n_components)
    X_reduced = pca_patch.fit_transform(X_patches)
    X_reconstructed = pca_patch.inverse_transform(X_reduced)

    reconstructed_img = np.zeros_like(dog_resized, dtype=np.float32)
    idx = 0
    for r in range(0, 256, patch_size):
        for c in range(0, 256, patch_size):
            reconstructed_img[r : r + patch_size, c : c + patch_size] = X_reconstructed[idx].reshape(
                patch_size, patch_size
            )
            idx += 1
    reconstructed_img = np.clip(reconstructed_img, 0, 255).astype(np.uint8)

    explained_ratio = pca_patch.explained_variance_ratio_.sum() * 100
    print(f"Patch data shape: original={X_patches.shape} -> reduced={X_reduced.shape}")
    print(f"Variance retained with {n_components} PCs: {explained_ratio:.2f}%")

    # Part B: Project 5 animal images (10,000-D -> 2-D) using PCA
    animal_names = ["dog", "elephant", "horse", "cat", "cow"]
    animal_vectors = []
    for name in animal_names:
        img = cv2.imread(os.path.join("images", f"{name}.jpg"), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(img, (100, 100), interpolation=cv2.INTER_AREA)
        animal_vectors.append(small.ravel())
    X_animals = np.array(animal_vectors, dtype=np.float32)  # (5, 10000)

    pca_2d = PCA(n_components=2)
    animals_2d = pca_2d.fit_transform(X_animals)
    print(f"Animal dataset shape: original={X_animals.shape} -> reduced={animals_2d.shape}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(dog_resized, cmap="gray")
    axes[0].set_title("Original Dog (256 dims/patch)")
    axes[0].axis("off")

    axes[1].imshow(reconstructed_img, cmap="gray")
    axes[1].set_title(f"PCA Reconstructed ({n_components} PCs, {explained_ratio:.1f}% var)")
    axes[1].axis("off")

    axes[2].scatter(animals_2d[:, 0], animals_2d[:, 1], s=120, color="teal")
    for i, name in enumerate(animal_names):
        axes[2].annotate(name.capitalize(), (animals_2d[i, 0], animals_2d[i, 1]), xytext=(6, 6), textcoords="offset points")
    axes[2].set_title("2D PCA Projection of 5 Animal Images")
    axes[2].set_xlabel("PC 1")
    axes[2].set_ylabel("PC 2")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "17_pca_dimensionality_reduction.png"), dpi=150)
    if os.environ.get("CV_LAB_NO_SHOW") != "1":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
