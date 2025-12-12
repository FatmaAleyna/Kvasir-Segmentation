"""
Inference and visualization script for polyp segmentation.
"""
import os
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from config import MODEL_SAVE_PATH, PREDICTION_THRESHOLD, SAMPLE_MASKS_DIR
from data_loader import load_data_paths, split_data, get_base_transform


def predict_single_image(model, image_path, threshold=PREDICTION_THRESHOLD):
    """
    Predict segmentation mask for a single image.

    Args:
        model: Trained Keras model
        image_path: Path to input image
        threshold: Threshold for binary segmentation

    Returns:
        Tuple of (original_image, raw_probabilities, binary_mask)
    """
    # Read and preprocess image
    original_image = cv2.imread(image_path)
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    # Apply same preprocessing as during training
    transform = get_base_transform()
    augmented = transform(image=original_image, mask=np.zeros_like(original_image[:, :, 0]))
    preprocessed_image = augmented['image']

    # Predict
    preprocessed_image = np.expand_dims(preprocessed_image, axis=0)
    prediction = model.predict(preprocessed_image, verbose=0)

    # Extract probabilities and apply threshold
    raw_probabilities = prediction[0, :, :, 0]
    binary_mask = (raw_probabilities > threshold).astype(np.uint8)

    return original_image, raw_probabilities, binary_mask


def visualize_prediction(
        image_path,
        mask_path,
        model,
        save_path=None,
        threshold=PREDICTION_THRESHOLD
):
    """
    Visualize original image, ground truth, and prediction.

    Args:
        image_path: Path to input image
        mask_path: Path to ground truth mask
        model: Trained Keras model
        save_path: Path to save visualization (optional)
        threshold: Threshold for binary segmentation
    """
    # Read ground truth
    original_image = cv2.imread(image_path)
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    ground_truth = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    ground_truth = (ground_truth > 0).astype(np.uint8)

    # Get prediction
    _, raw_probabilities, binary_mask = predict_single_image(model, image_path, threshold)

    # Create visualization
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')

    axes[1].imshow(raw_probabilities, cmap='gray')
    axes[1].set_title('Prediction Probability', fontsize=14)
    axes[1].axis('off')

    axes[2].imshow(binary_mask, cmap='gray')
    axes[2].set_title(f'Predicted Mask (threshold={threshold})', fontsize=14)
    axes[2].axis('off')

    axes[3].imshow(ground_truth, cmap='gray')
    axes[3].set_title('Ground Truth', fontsize=14)
    axes[3].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")

    plt.show()


def generate_sample_predictions(
        model_path=MODEL_SAVE_PATH,
        num_samples=5,
        output_dir=SAMPLE_MASKS_DIR
):
    """
    Generate sample predictions for visualization.

    Args:
        model_path: Path to trained model
        num_samples: Number of samples to generate
        output_dir: Directory to save visualizations
    """
    print("=" * 60)
    print("GENERATING SAMPLE PREDICTIONS")
    print("=" * 60)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    print("\nLoading data paths...")
    image_paths, mask_paths = load_data_paths()
    _, X_val, _, y_val = split_data(image_paths, mask_paths)

    # Load model
    print(f"Loading model from: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = load_model(model_path, compile=False)
    print("Model loaded successfully\n")

    # Generate random samples
    indices = np.random.choice(len(X_val), size=min(num_samples, len(X_val)), replace=False)

    for i, idx in enumerate(indices):
        print(f"Processing sample {i + 1}/{len(indices)}...")

        image_path = X_val[idx]
        mask_path = y_val[idx]

        # Get filename
        filename = os.path.basename(image_path).replace('.jpg', '_prediction.png')
        save_path = os.path.join(output_dir, filename)

        # Visualize and save
        visualize_prediction(
            image_path=image_path,
            mask_path=mask_path,
            model=model,
            save_path=save_path
        )

    print(f"\n{'=' * 60}")
    print(f"Generated {len(indices)} sample predictions")
    print(f"Saved to: {output_dir}")
    print("=" * 60)


def main():
    """Command-line interface for inference."""
    parser = argparse.ArgumentParser(description='Generate predictions for Kvasir dataset')
    parser.add_argument('--model-path', type=str, default=MODEL_SAVE_PATH,
                        help=f'Path to trained model (default: {MODEL_SAVE_PATH})')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Number of sample predictions to generate (default: 5)')
    parser.add_argument('--output-dir', type=str, default=SAMPLE_MASKS_DIR,
                        help=f'Output directory (default: {SAMPLE_MASKS_DIR})')
    parser.add_argument('--threshold', type=float, default=PREDICTION_THRESHOLD,
                        help=f'Prediction threshold (default: {PREDICTION_THRESHOLD})')

    args = parser.parse_args()

    generate_sample_predictions(
        model_path=args.model_path,
        num_samples=args.num_samples,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()