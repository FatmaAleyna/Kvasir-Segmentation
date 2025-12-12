"""
Custom metrics and loss functions for medical image segmentation.
"""
import tensorflow as tf
from tensorflow.keras import backend as K
import segmentation_models as sm


def dice_coef(y_true, y_pred, smooth=1e-6):
    """
    Dice Coefficient metric for segmentation tasks.

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        smooth: Smoothing factor to avoid division by zero

    Returns:
        Dice coefficient score
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def bce_dice_loss(y_true, y_pred):
    """
    Combined Binary Cross-Entropy and Dice Loss.
    Industry standard for imbalanced medical image segmentation.

    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks

    Returns:
        Combined loss value
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice_loss = sm.losses.DiceLoss()(y_true, y_pred)
    return bce + dice_loss


def calculate_iou_from_dice(dice_score):
    """
    Calculate IoU (Intersection over Union) from Dice score.
    Formula: IoU = Dice / (2 - Dice)

    Args:
        dice_score: Dice coefficient

    Returns:
        IoU score
    """
    return dice_score / (2 - dice_score)