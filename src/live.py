"""Real-time webcam processing for streamlit-webrtc.

Every frame is drawn instantly using the newest analysis result. The heavy
multi-model analysis runs in a background thread on the latest frame, so the
video stays smooth.
"""
from __future__ import annotations

import threading

import av
import cv2
from streamlit_webrtc import VideoProcessorBase

import config
from src.analysis import SkinAnalyzer


class LiveProcessor(VideoProcessorBase):
    analyzer: SkinAnalyzer = None  # set by app.py before the stream starts

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._latest = None
        self._busy = False
        self._frame_idx = 0
        self.show_segmentation = True
        self.every_n = config.LIVE_ANALYSIS_EVERY_N
        self.last_frame = None

    def _worker(self, frame):
        try:
            res = self.analyzer.analyze(frame, use_sam=self.show_segmentation, draw=False)
            with self._lock:
                self._latest = res
        except Exception as e:  # never kill the stream
            print("[live]", e)
        finally:
            self._busy = False

    def latest(self):
        with self._lock:
            return self._latest

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        self._frame_idx += 1
        self.last_frame = img

        if self.analyzer is not None and not self._busy and self._frame_idx % self.every_n == 0:
            self._busy = True
            threading.Thread(target=self._worker, args=(img.copy(),), daemon=True).start()

        res = self.latest()
        out = img
        if res and res.get("face_found") and res["image"].shape == img.shape:
            fb = res["face_box"]
            if self.show_segmentation and res.get("_masks"):
                out = SkinAnalyzer.draw_segmentation(img, fb, res["detections"], res["_masks"])
                out = SkinAnalyzer.draw_boxes(out, fb, res["detections"])
            else:
                out = SkinAnalyzer.draw_boxes(img, fb, res["detections"])
            cv2.putText(out, f"Skin {res['overall']}/100  Age {res['skin_age']}  {res['skin_type']}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            out = img.copy()
            cv2.putText(out, "Looking for face..." if res is None or not res.get("face_found") else "",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(out, format="bgr24")
