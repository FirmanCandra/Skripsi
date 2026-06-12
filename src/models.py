import tensorflow as tf
from tensorflow import keras


def _get_data_augmentation():
    """
    Augmentasi hanya aktif saat training.
    Saat validation/test, layer ini otomatis tidak melakukan augmentasi.
    """
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.05),
            keras.layers.RandomZoom(0.10),
            keras.layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )


def _build_base_model(model_name: str, input_shape):
    """
    Membuat backbone pretrained ImageNet.
    include_preprocessing=True membuat model menerima input pixel 0-255.
    """
    model_name = model_name.lower()

    if model_name == "mobilenetv3":
        return keras.applications.MobileNetV3Small(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            include_preprocessing=True,
        )

    if model_name == "efficientnetv2b0":
        return keras.applications.EfficientNetV2B0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            include_preprocessing=True,
        )

    raise ValueError(
        f"Model tidak dikenal: {model_name}. "
        "Gunakan 'mobilenetv3' atau 'efficientnetv2b0'."
    )


def build_model(model_name: str,
                image_size=(224, 224),
                dense_units=128,
                dropout=0.30,
                base_trainable=False):
    """
    Arsitektur:
    Input
    -> Augmentasi
    -> Backbone pretrained ImageNet
    -> GlobalAveragePooling2D
    -> Dropout
    -> Dense
    -> Dropout
    -> Dense sigmoid
    """
    input_shape = (*image_size, 3)

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = _get_data_augmentation()(inputs)

    base_model = _build_base_model(model_name, input_shape=input_shape)
    base_model.trainable = base_trainable

    # Jika backbone dibekukan, training=False membantu menjaga BatchNorm tetap stabil.
    x = base_model(x, training=base_trainable)

    x = keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = keras.layers.Dropout(dropout, name="dropout_1")(x)
    x = keras.layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    x = keras.layers.Dropout(dropout, name="dropout_2")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs, outputs, name=model_name)
    return model
