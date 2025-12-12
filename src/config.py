"""
Configuration file for Kvasir Segmentation project.
Contains all hyperparameters and paths.
"""
import os

# ==================== DATA PATHS ====================
BASE_PATH = 'data/Kvasir-SEG'
IMAGE_DIR = os.path.join(BASE_PATH, 'images')
MASK_DIR = os.path.join(BASE_PATH, 'masks')

# ==================== MODEL PARAMETERS ====================
IMG_WIDTH = 256
IMG_HEIGHT = 256
IMG_CHANNELS = 3
BACKBONE = 'mobilenetv2'  # MobileNetV2 for efficiency

# ==================== TRAINING PARAMETERS ====================
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-5  # Very slow learning rate
TEST_SIZE = 0.2  # 20% for validation
RANDOM_STATE = 42

# ==================== CALLBACKS ====================
PATIENCE = 20  # Early stopping patience
MONITOR_METRIC = 'val_dice_coef'  # Primary metric to monitor
MONITOR_MODE = 'max'  # Higher is better for Dice

# ==================== PATHS ====================
MODEL_SAVE_PATH = 'models/best_model.keras'
RESULTS_DIR = 'results'
SAMPLE_MASKS_DIR = os.path.join(RESULTS_DIR, 'sample_masks')

# ==================== AUGMENTATION ====================
AUGMENTATION_CONFIG = {
    'horizontal_flip_prob': 0.5,
    'vertical_flip_prob': 0.5,
    'rotation_limit': 35,
    'rotation_prob': 0.7,
    'elastic_transform_prob': 0.5,
    'elastic_alpha': 120,
    'elastic_sigma': 6.0,  # 120 * 0.05
    'elastic_alpha_affine': 3.6  # 120 * 0.03
}

# ==================== INFERENCE ====================
PREDICTION_THRESHOLD = 0.5  # Threshold for binary segmentation