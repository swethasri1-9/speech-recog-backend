"""
inference_tf.py
----------------
Loads a Keras/TF `.h5` model and exposes `predict(wav_bytes) -> str`.

Assumptions
-----------
* Model was trained on 16 kHz mono waveforms padded/trimmed to 4 s
  (64 000 samples).  Modify MAX_LEN or preprocessing if that’s not true.
* The final layer produces un-normalised logits for `NUM_CLASSES` emotions.

Dependencies: tensorflow, librosa, numpy
"""
from __future__ import annotations

import io
import numpy as np
import tensorflow as tf
import librosa

# --------------------------------------------------------------------------- #
# Configuration (keep label order identical to training time!)
# --------------------------------------------------------------------------- #
LABELS: list[str] = ["happy", "neutral", "angry", "sad"]
TARGET_SR: int = 16_000          # Hz
CLIP_SECONDS: int = 4
MAX_LEN: int = TARGET_SR * CLIP_SECONDS  # 64 000 samples

# --------------------------------------------------------------------------- #
# Load model once at import time
# --------------------------------------------------------------------------- #
MODEL = tf.keras.models.load_model("models/wav2vec_emotion.h5")


def _preprocess(wav_bytes: bytes) -> np.ndarray:
    """Convert raw audio bytes into a batch tensor expected by the model."""
    # 1. Decode ▸ mono float32 signal
    y, sr = librosa.load(io.BytesIO(wav_bytes), sr=None, mono=True)

    # 2. Resample to training SR
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

    # 3. Pad/trim to fixed length
    if len(y) > MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))

    # 4. Add batch dimension → shape (1, MAX_LEN)
    return np.expand_dims(y, axis=0).astype(np.float32)


@tf.function
def _predict_tensor(x: tf.Tensor) -> tf.Tensor:
    """Internal graph-compiled forward pass."""
    return MODEL(x, training=False)


def predict(wav_bytes: bytes) -> str:
    """Return the emotion label for the given raw audio bytes."""
    x = _preprocess(wav_bytes)
    logits = _predict_tensor(x)
    label_id = int(tf.math.argmax(logits, axis=-1)[0])
    return LABELS[label_id]
