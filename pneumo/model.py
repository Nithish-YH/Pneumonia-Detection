"""Model definitions.

Both models take a (size, size, 1) uint8-range grayscale image and do their own scaling
inside the network, so the app only has to call preprocess() and feed the result.
  * "cnn"         - our own CNN, trained from scratch (main model)
  * "mobilenetv2" - ImageNet-pretrained MobileNetV2, fine-tuned (comparison / transfer learning)
"""
import keras
from keras import layers


def augmentation():
    # No horizontal flip: the heart is on the left, so flipped X-rays are not realistic.
    return keras.Sequential([
        layers.RandomRotation(0.03),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.15),
    ], name="augment")


def _conv_block(x, filters, name):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.ReLU(name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.ReLU(name=f"{name}_relu2")(x)
    return layers.MaxPooling2D(name=f"{name}_pool")(x)


def build_cnn(size, dropout=0.4):
    inp = keras.Input((size, size, 1), name="xray")
    x = augmentation()(inp)
    x = layers.Rescaling(1 / 255.0, name="scale")(x)
    for i, f in enumerate([32, 64, 128, 256]):
        x = _conv_block(x, f, f"block{i + 1}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)
    return keras.Model(inp, out, name="pneumonia_cnn"), "block4_relu2"


def build_mobilenetv2(size, dropout=0.3):
    inp = keras.Input((size, size, 1), name="xray")
    x = augmentation()(inp)
    x = layers.Concatenate(name="to_rgb")([x, x, x])
    x = layers.Rescaling(1 / 127.5, offset=-1, name="scale")(x)  # MobileNetV2 expects [-1, 1]
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x)
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)
    return keras.Model(inp, out, name="pneumonia_mobilenetv2"), "out_relu"


def build(arch, size):
    if arch == "cnn":
        return build_cnn(size)
    if arch == "mobilenetv2":
        return build_mobilenetv2(size)
    raise ValueError(f"unknown arch {arch}")
