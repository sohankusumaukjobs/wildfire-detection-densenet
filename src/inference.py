import cv2
import numpy as np
import argparse
import os
from tensorflow.keras.models import load_model

# Import preprocessing pipeline
from preprocessing import ycbcr_msr

# ----------------------------
# Configuration
# ----------------------------
IMG_SIZE = 224
THRESHOLD = 0.5


# ----------------------------
# Image preprocessing
# ----------------------------
def preprocess_image(image_path):
    """
    Load and preprocess an image for inference.
    Steps:
    1. Read image
    2. Convert BGR → RGB
    3. Apply YCbCr + MSR preprocessing
    4. Resize to model input size
    5. Normalize
    6. Expand batch dimension
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Failed to load image. Unsupported format.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Apply same preprocessing used during training
    image = ycbcr_msr(image)

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    return image


# ----------------------------
# Prediction
# ----------------------------
def run_inference(image_path, model_path):
    """
    Run wildfire detection on a single image.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    print("\nLoading model...")
    model = load_model(model_path)

    print("Preprocessing image...")
    image = preprocess_image(image_path)

    print("Running inference...")
    prediction = model.predict(image)[0][0]

    if prediction >= THRESHOLD:
        label = "🔥 FIRE DETECTED"
        confidence = prediction
    else:
        label = "🌲 NO FIRE"
        confidence = 1 - prediction

    print("\n" + "=" * 55)
    print(f"Prediction  : {label}")
    print(f"Confidence  : {confidence * 100:.2f}%")
    print("=" * 55 + "\n")


# ----------------------------
# CLI entry point
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wildfire Detection Inference using DenseNet"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="models/densenet/fire_detection_densenet_model_preprocessed.h5",
        help="Path to trained DenseNet model (.h5)"
    )

    args = parser.parse_args()

    run_inference(args.image, args.model)
