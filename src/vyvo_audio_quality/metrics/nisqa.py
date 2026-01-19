"""NISQA - Non-Intrusive Speech Quality Assessment."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from vyvo_audio_quality.core.base import MetricBase


class NISQA(MetricBase):
    """
    NISQA (Non-Intrusive Speech Quality Assessment) metric.

    Predicts Mean Opinion Score (MOS) without requiring a reference signal.
    Uses a CNN-LSTM architecture trained on multiple speech quality datasets.

    Attributes:
        score_rate: Required sample rate (48000 Hz)
        intrusive: False (no reference needed)

    Returns:
        Dictionary with scores:
            - mos_pred: Overall MOS prediction (1-5)
            - noi_pred: Noisiness prediction
            - dis_pred: Discontinuity prediction
            - col_pred: Coloration prediction
            - loud_pred: Loudness prediction
    """

    def __init__(self, device: str = "auto", model_path: Optional[str] = None):
        """
        Initialize NISQA metric.

        Args:
            device: Compute device ("auto", "cuda", "cpu")
            model_path: Path to NISQA model weights (optional)
        """
        super().__init__(
            name="NISQA",
            intrusive=False,
            score_rate=48000,
            device=device,
        )
        self.model_path = model_path

    def load_model(self) -> None:
        """Load the NISQA model."""
        try:
            # Try to use VyvoData's NISQA if available
            from vyvodata.tools.speechscore.scores.nisqa.cal_nisqa import (
                load_nisqa_model,
            )

            if self.model_path is None:
                # Use VyvoData's default model path
                import vyvodata

                vyvodata_path = Path(vyvodata.__file__).parent
                self.model_path = str(
                    vyvodata_path
                    / "tools/speechscore/scores/nisqa/weights/nisqa.tar"
                )

            self.model = load_nisqa_model(self.model_path, device=str(self._device))
            self.model.eval()

        except ImportError:
            raise ImportError(
                "VyvoData is required for NISQA metric. "
                "Install with: pip install git+https://github.com/Vyvo-Labs/VyvoData.git"
            )

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute NISQA scores for audio.

        Args:
            audio: Audio signal (1D numpy array)
            sample_rate: Sample rate of input audio
            reference: Not used (NISQA is non-intrusive)

        Returns:
            Dictionary with NISQA scores
        """
        # Ensure mono
        audio = self._ensure_mono(audio)

        # Resample to 48kHz if needed
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        try:
            from vyvodata.tools.speechscore.scores.nisqa.cal_nisqa import cal_NISQA

            scores = cal_NISQA(self.model, audio)

            # Extract scalar values
            result = {}
            for key, value in scores.items():
                if isinstance(value, list):
                    result[key] = float(value[0]) if value else 0.0
                else:
                    result[key] = float(value)

            return result

        except Exception as e:
            raise RuntimeError(f"NISQA computation failed: {e}")


def compute_nisqa(
    audio: np.ndarray,
    sample_rate: int,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Convenience function to compute NISQA scores.

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        device: Compute device

    Returns:
        Dictionary with NISQA scores
    """
    metric = NISQA(device=device)
    return metric(audio, sample_rate)
