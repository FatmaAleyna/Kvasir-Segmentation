"""
Evaluation script for trained Kvasir segmentation model.
"""
import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from config import MODEL_SAVE_PATH, BATCH_SIZE
from data_loader import (
    load_data_paths, split_data,
    KvasirDataGenerator, get_base_transform
)
from metrics import dice_coef, calculate_iou_from_dice


def evaluate_model(
        model_path=MODEL_SAVE_PATH,
        batch_size=BATCH_SIZE
):
    """
    Evaluate trained model on validation set.

    Args:
        model_path: Path to trained model
        batch_size: Batch size for evaluation

    Returns:
        Dictionary with evaluation metrics
    """
    print("=" * 60)
    print("KVASIR POLYP SEGMENTATION - EVALUATION")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading data paths...")
    image_paths, mask_paths = load_data_paths()

    # Split data (use same split as training)
    print("\n[2/4] Splitting data...")
    _, X_val, _, y_val = split_data(image_paths, mask_paths)

    # Create test generator
    print("\n[3/4] Creating test generator...")
    test_generator = KvasirDataGenerator(
        X_val, y_val,
        batch_size=1,  # Evaluate one image at a time
        transform=get_base_transform()
    )

    print(f"Test samples: {len(test_generator)}")

    # Load model
    print("\n[4/4] Loading model...")
    print(f"Model path: {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = load_model(model_path, compile=False)
    print("Model loaded successfully")

    # Manual evaluation loop
    print("\n" + "=" * 60)
    print("Evaluating model on validation set...")
    print("=" * 60 + "\n")

    dice_metric = tf.keras.metrics.Mean(name='dice_coef')
    acc_metric = tf.keras.metrics.BinaryAccuracy(name='accuracy')

    for i in range(len(test_generator)):
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(test_generator)} images...")

        # Get batch
        x_test, y_test = test_generator[i]

        # Predict
        y_pred = model.predict(x_test, verbose=0)

        # Calculate Dice score for this batch
        batch_dice = dice_coef(y_test, y_pred)

        # Update metrics
        dice_metric.update_state(batch_dice)
        acc_metric.update_state(y_test, y_pred)

    # Get final results
    final_dice = dice_metric.result().numpy()
    final_acc = acc_metric.result().numpy()
    final_iou = calculate_iou_from_dice(final_dice)

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Dice Coefficient: {final_dice * 100:.2f}%")
    print(f"IoU (Jaccard):    {final_iou * 100:.2f}%")
    print(f"Accuracy:         {final_acc * 100:.2f}%")
    print("=" * 60 + "\n")

    results = {
        'dice_coefficient': float(final_dice),
        'iou': float(final_iou),
        'accuracy': float(final_acc)
    }

    return results


def main():
    """Command-line interface for evaluation."""
    parser = argparse.ArgumentParser(description='Evaluate Kvasir segmentation model')
    parser.add_argument('--model-path', type=str, default=MODEL_SAVE_PATH,
                        help=f'Path to trained model (default: {MODEL_SAVE_PATH})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')

    args = parser.parse_args()

    results = evaluate_model(
        model_path=args.model_path,
        batch_size=args.batch_size
    )

    return results


if __name__ == '__main__':
    main()