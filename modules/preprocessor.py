import numpy as np
from PIL import Image
import os

def preprocess_image(image_input, target_size=(224, 224)):
    """
    Preprocess a single image for ResNet-50 input.
    Accepts file path or PIL Image object.
    Returns normalized numpy array of shape (1, 224, 224, 3)
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('RGB')
    else:
        img = image_input.convert('RGB')

    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)

    # Normalize to [0, 1]
    img_array = img_array / 255.0

    # ResNet-50 specific normalization (ImageNet mean/std)
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img_array = (img_array - mean) / std

    # Expand dims to (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def preprocess_batch(image_paths, target_size=(224, 224)):
    """
    Preprocess a batch of images from file paths.
    Returns numpy array of shape (N, 224, 224, 3)
    """
    batch = []
    valid_paths = []

    for path in image_paths:
        try:
            processed = preprocess_image(path, target_size)
            batch.append(processed[0])
            valid_paths.append(path)
        except Exception as e:
            print(f"Skipping {path}: {e}")

    return np.array(batch), valid_paths