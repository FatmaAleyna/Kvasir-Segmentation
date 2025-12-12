"""
Training script for Kvasir polyp segmentation.
"""
import os
import argparse
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from config import (
    BATCH_SIZE, EPOCHS, MODEL_SAVE_PATH,
    PATIENCE, MONITOR_METRIC, MONITOR_MODE
)
from data_loader import (
    load_data_paths, split_data,
    KvasirDataGenerator, get_train_transform, get_base_transform
)
from model import get_model


def create_callbacks(model_save_path=MODEL_SAVE_PATH):
    """
    Create training callbacks.

    Args:
        model_save_path: Path to save best model

    Returns:
        List of callbacks
    """
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    checkpoint = ModelCheckpoint(
        filepath=model_save_path,
        monitor=MONITOR_METRIC,
        mode=MONITOR_MODE,
        save_best_only=True,
        verbose=1
    )

    early_stop = EarlyStopping(
        monitor=MONITOR_METRIC,
        mode=MONITOR_MODE,
        patience=PATIENCE,
        verbose=1,
        restore_best_weights=True
    )

    return [checkpoint, early_stop]


def train(
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        model_save_path=MODEL_SAVE_PATH
):
    """
    Main training function.

    Args:
        batch_size: Batch size for training
        epochs: Number of epochs
        model_save_path: Path to save best model

    Returns:
        Training history
    """
    print("=" * 60)
    print("KVASIR POLYP SEGMENTATION - TRAINING")
    print("=" * 60)

    # Load data
    print("\n[1/5] Loading data paths...")
    image_paths, mask_paths = load_data_paths()

    # Split data
    print("\n[2/5] Splitting data into train/validation...")
    X_train, X_val, y_train, y_val = split_data(image_paths, mask_paths)

    # Create data generators
    print("\n[3/5] Creating data generators...")
    train_generator = KvasirDataGenerator(
        X_train, y_train,
        batch_size=batch_size,
        transform=get_train_transform()
    )

    val_generator = KvasirDataGenerator(
        X_val, y_val,
        batch_size=batch_size,
        transform=get_base_transform()
    )

    print(f"Training steps per epoch: {len(train_generator)}")
    print(f"Validation steps per epoch: {len(val_generator)}")

    # Create model
    print("\n[4/5] Creating and compiling model...")
    model = get_model(show_summary=True)

    # Create callbacks
    callbacks = create_callbacks(model_save_path)

    # Train
    print("\n[5/5] Starting training...")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Monitoring: {MONITOR_METRIC}")
    print(f"Model will be saved to: {model_save_path}")
    print("=" * 60 + "\n")

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        steps_per_epoch=len(train_generator),
        validation_steps=len(val_generator),
        callbacks=callbacks
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print("=" * 60)

    return history


def main():
    """Command-line interface for training."""
    parser = argparse.ArgumentParser(description='Train Kvasir segmentation model')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help=f'Number of epochs (default: {EPOCHS})')
    parser.add_argument('--model-path', type=str, default=MODEL_SAVE_PATH,
                        help=f'Path to save model (default: {MODEL_SAVE_PATH})')

    args = parser.parse_args()

    history = train(
        batch_size=args.batch_size,
        epochs=args.epochs,
        model_save_path=args.model_path
    )

    return history


if __name__ == '__main__':
    main()