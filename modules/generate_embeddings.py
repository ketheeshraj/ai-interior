import os
import numpy as np
from modules.feature_extractor import FeatureExtractor

# Paths based on YOUR project structure
DATASET_PATH = "data/furniture_images"
SAVE_PATH = "data/embeddings"

def main():
    extractor = FeatureExtractor()

    embeddings = []
    image_paths = []

    print("🔄 Generating embeddings...")

    # Loop through categories
    for category in os.listdir(DATASET_PATH):
        category_path = os.path.join(DATASET_PATH, category)

        if not os.path.isdir(category_path):
            continue

        print(f"Processing category: {category}")

        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)

            # Skip non-images safely
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            try:
                emb = extractor.extract(img_path)
                embeddings.append(emb)
                image_paths.append(img_path)

            except Exception as e:
                print(f"Skipped {img_path} -> {e}")

    embeddings = np.array(embeddings)
    image_paths = np.array(image_paths)

    os.makedirs(SAVE_PATH, exist_ok=True)

    np.save(os.path.join(SAVE_PATH, "embeddings.npy"), embeddings)
    np.save(os.path.join(SAVE_PATH, "paths.npy"), image_paths)

    print("✅ Embeddings generated successfully!")
    print("Total images processed:", len(image_paths))


if __name__ == "__main__":
    main()