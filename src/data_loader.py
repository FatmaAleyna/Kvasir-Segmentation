"""
Data loading, preprocessing and augmentation utilities.
"""
import os
import glob
import numpy as np
import cv2
import albumentations as A
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import Sequence

from config import (
    IMAGE_DIR, MASK_DIR, IMG_HEIGHT, IMG_WIDTH,
    TEST_SIZE, RANDOM_STATE, AUGMENTATION_CONFIG
)


def load_data_paths(image_dir=IMAGE_DIR, mask_dir=MASK_DIR):
    """
    Load image and mask file paths.

    Args:
        image_dir: Directory containing images
        mask_dir: Directory containing masks

    Returns:
        Tuple of (image_paths, mask_paths)
    """
    image_paths = sorted(glob.glob(os.path.join(image_dir, '*.jpg')))
    mask_paths = [p.replace(image_dir, mask_dir) for p in image_paths]

    print(f"Found {len(image_paths)} image-mask pairs")

    if len(image_paths) == 0:
        raise ValueError(f"No images found in {image_dir}")

    return image_paths, mask_paths


def split_data(image_paths, mask_paths, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Split data into train and validation sets.

    Args:
        image_paths: List of image paths
        mask_paths: List of mask paths
        test_size: Fraction of data for validation
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    X_train, X_val, y_train, y_val = train_test_split(
        image_paths, mask_paths,
        test_size=test_size,
        random_state=random_state
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    return X_train, X_val, y_train, y_val


def get_base_transform(height=IMG_HEIGHT, width=IMG_WIDTH):
    """
    Basic transformation: resize and normalize only.
    Used for validation data.

    Args:
        height: Target height
        width: Target width

    Returns:
        Albumentations transform pipeline
    """
    return A.Compose([
        A.Resize(height=height, width=width, interpolation=cv2.INTER_NEAREST),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ])


def get_train_transform(height=IMG_HEIGHT, width=IMG_WIDTH):
    """
    Aggressive augmentation for training data to prevent overfitting.

    Args:
        height: Target height
        width: Target width

    Returns:
        Albumentations transform pipeline with augmentations
    """
    cfg = AUGMENTATION_CONFIG

    return A.Compose([
        A.Resize(height=height, width=width, interpolation=cv2.INTER_NEAREST),
        A.HorizontalFlip(p=cfg['horizontal_flip_prob']),
        A.VerticalFlip(p=cfg['vertical_flip_prob']),
        A.Rotate(limit=cfg['rotation_limit'], p=cfg['rotation_prob']),
        A.ElasticTransform(
            p=cfg['elastic_transform_prob'],
            alpha=cfg['elastic_alpha'],
            sigma=cfg['elastic_sigma'],
            alpha_affine=cfg['elastic_alpha_affine']
        ),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ])


class KvasirDataGenerator(Sequence):
    """
    Custom data generator for Kvasir dataset.
    Reads images from disk on-the-fly with optional augmentation.
    """

    def __init__(self, image_paths, mask_paths, batch_size, transform=None):
        """
        Args:
            image_paths: List of image file paths
            mask_paths: List of mask file paths
            batch_size: Batch size
            transform: Albumentations transform pipeline
        """
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.batch_size = batch_size
        self.transform = transform
        self.indexes = np.arange(len(self.image_paths))

    def __len__(self):
        """Number of batches per epoch."""
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        """Generate one batch of data."""
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_image_paths = [self.image_paths[i] for i in batch_indexes]
        batch_mask_paths = [self.mask_paths[i] for i in batch_indexes]

        batch_images = []
        batch_masks = []

        for img_path, mask_path in zip(batch_image_paths, batch_mask_paths):
            # Read image
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Read mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 0).astype(np.float32)  # Convert to binary (0 or 1)

            # Apply transformations
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']

            # Add channel dimension to mask
            mask = np.expand_dims(mask, axis=-1)

            batch_images.append(image)
            batch_masks.append(mask)

        return np.array(batch_images, dtype=np.float32), np.array(batch_masks, dtype=np.float32)

    def on_epoch_end(self):
        """Shuffle data at the end of each epoch."""
        np.random.shuffle(self.indexes)