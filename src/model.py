"""
U-Net model definition and creation utilities.
"""
import segmentation_models as sm
import tensorflow as tf

from config import IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS, BACKBONE, LEARNING_RATE
from metrics import dice_coef, bce_dice_loss

# Set framework for segmentation_models library
sm.set_framework('tf.keras')


def create_unet_model(
        backbone=BACKBONE,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
        encoder_weights='imagenet',
        encoder_freeze=False
):
    """
    Create U-Net model with specified backbone.

    Args:
        backbone: Encoder backbone architecture (e.g., 'mobilenetv2', 'resnet34')
        input_shape: Input image shape (height, width, channels)
        encoder_weights: Pre-trained weights ('imagenet' or None)
        encoder_freeze: Whether to freeze encoder weights

    Returns:
        Compiled Keras model
    """
    print(f"Creating U-Net model with {backbone} backbone...")

    model = sm.Unet(
        backbone,
        input_shape=input_shape,
        classes=1,  # Binary segmentation
        activation='sigmoid',
        encoder_weights=encoder_weights,
        encoder_freeze=encoder_freeze,
        decoder_use_batchnorm=True
    )

    print(f"Model created successfully")
    print(f"Total parameters: {model.count_params():,}")

    return model


def compile_model(model, learning_rate=LEARNING_RATE):
    """
    Compile model with optimizer, loss, and metrics.

    Args:
        model: Keras model to compile
        learning_rate: Learning rate for optimizer

    Returns:
        Compiled model
    """
    print(f"Compiling model with learning rate: {learning_rate}")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    metrics = [
        dice_coef,  # Custom Dice coefficient
        'accuracy'  # Binary accuracy
    ]

    model.compile(
        optimizer=optimizer,
        loss=bce_dice_loss,  # Combined BCE + Dice loss
        metrics=metrics
    )

    print("Model compiled successfully")
    print(f"Loss: BCE + Dice Loss")
    print(f"Metrics: Dice Coefficient, Binary Accuracy")

    return model


def get_model(
        backbone=BACKBONE,
        learning_rate=LEARNING_RATE,
        show_summary=True
):
    """
    Create and compile a complete U-Net model.

    Args:
        backbone: Encoder backbone architecture
        learning_rate: Learning rate for optimizer
        show_summary: Whether to print model summary

    Returns:
        Compiled Keras model
    """
    model = create_unet_model(backbone=backbone)
    model = compile_model(model, learning_rate=learning_rate)

    if show_summary:
        print("\n" + "=" * 60)
        model.summary()
        print("=" * 60 + "\n")

    return model