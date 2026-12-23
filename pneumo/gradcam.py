"""Grad-CAM: which parts of the X-ray pushed the model towards its prediction."""
import numpy as np
import tensorflow as tf
import keras
from PIL import Image


def _replay_sequential(model, layer_name):
    """For Sequential models (e.g. the baseline .h5): rebuild as a functional graph."""
    inp = keras.Input(model.input_shape[1:])
    x, conv_out = inp, None
    for layer in model.layers:
        x = layer(x)
        if layer.name == layer_name:
            conv_out = x
    return keras.Model(inp, [conv_out, x])


def last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D) or "relu" in layer.name:
            if len(layer.output.shape) == 4:
                return layer.name
    raise ValueError("no conv layer found")


class GradCAM:
    def __init__(self, model, layer_name=None):
        layer_name = layer_name or last_conv_layer(model)
        if isinstance(model, keras.Sequential):
            self.grad_model = _replay_sequential(model, layer_name)
        else:
            self.grad_model = keras.Model(model.inputs,
                                          [model.get_layer(layer_name).output, model.output])

    def heatmap(self, x):
        """x: model-ready batch of 1. Returns a (H, W) map in [0, 1] at conv resolution."""
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv, pred = self.grad_model(x, training=False)
            score = pred[:, 0]
        grads = tape.gradient(score, conv)
        weights = tf.reduce_mean(grads, axis=(1, 2))  # one weight per channel
        cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights[0], axis=-1)).numpy()
        return cam / cam.max() if cam.max() > 0 else cam


def overlay(gray_uint8, cam, alpha=0.45):
    """Colour the heatmap (jet-like) and blend it on the grayscale image. Returns RGB uint8."""
    h, w = gray_uint8.shape
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h),
                     Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    heat = np.stack([r, g, b], -1) * 255
    base = np.stack([gray_uint8] * 3, -1).astype(np.float32)
    a = (alpha * cam)[..., None]  # only tint where the model is looking
    return np.clip(base * (1 - a) + heat * a, 0, 255).astype(np.uint8)
