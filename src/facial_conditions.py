"""Facial condition classifier - Keras (finetuned_best.h5)."""
from __future__ import annotations

import cv2
import numpy as np

import config
from src import labels


class FacialConditions:
    def __init__(self, path=config.FACIAL_H5_PATH):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(str(path), compile=False)
        shp = self.model.input_shape
        if isinstance(shp, list):
            shp = shp[0]
        h, w = shp[1], shp[2]
        self.size = (int(w), int(h)) if h and w else tuple(config.FACIAL_INPUT_SIZE)
        oshp = self.model.output_shape
        if isinstance(oshp, list):
            oshp = oshp[0]
        self.n_out = int(oshp[-1])
        names = labels.names_for("facial", config.FACIAL_CLASSES)
        self.classes = names if len(names) == self.n_out else [f"class_{i}" for i in range(self.n_out)]
        self.names_ok = len(names) == self.n_out

    def predict(self, face_bgr: np.ndarray) -> dict:
        """Return {class_name: probability}."""
        if face_bgr is None or face_bgr.size == 0:
            return {}
        img = cv2.cvtColor(cv2.resize(face_bgr, self.size), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        probs = self.model.predict(img[None], verbose=0)[0].astype(float)
        if probs.min() < 0 or abs(probs.sum() - 1.0) > 0.05:
            e = np.exp(probs - probs.max())
            probs = e / e.sum()
        return {self.classes[i]: float(probs[i]) for i in range(len(probs))}
