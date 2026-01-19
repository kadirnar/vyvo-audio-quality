"""SRMR - Speech-to-Reverberation Modulation Energy Ratio."""

from typing import Any, Dict, Optional

import numpy as np

from vyvo_audio_quality.core.base import MetricBase


class SRMR(MetricBase):
    """
    SRMR (Speech-to-Reverberation Modulation Energy Ratio) metric.

    Non-intrusive metric for measuring speech quality and reverberation.
    Higher values indicate cleaner speech with less reverberation.

    Attributes:
        score_rate: Required sample rate (16000 Hz)
        intrusive: False (no reference needed)

    Returns:
        Dictionary with:
            - srmr: SRMR score
    """

    def __init__(
        self,
        n_cochlear_filters: int = 23,
        low_freq: int = 125,
        min_cf: int = 4,
        max_cf: int = 128,
        fast: bool = True,
        norm: bool = False,
    ):
        """
        Initialize SRMR metric.

        Args:
            n_cochlear_filters: Number of cochlear filters
            low_freq: Lowest frequency
            min_cf: Minimum center frequency
            max_cf: Maximum center frequency
            fast: Use fast computation
            norm: Apply normalization
        """
        super().__init__(
            name="SRMR",
            intrusive=False,
            score_rate=16000,
            device="cpu",
        )
        self.n_cochlear_filters = n_cochlear_filters
        self.low_freq = low_freq
        self.min_cf = min_cf
        self.max_cf = max_cf
        self.fast = fast
        self.norm = norm

    def load_model(self) -> None:
        """Load SRMR computation module."""
        try:
            # Try to import VyvoData's SRMR
            from vyvodata.tools.speechscore.scores.srmr.cal_srmr import cal_SRMR

            self._cal_srmr = cal_SRMR
        except ImportError:
            # Fallback to basic implementation
            self._cal_srmr = None

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute SRMR for audio.

        Args:
            audio: Audio signal (1D numpy array)
            sample_rate: Sample rate of input audio
            reference: Not used (SRMR is non-intrusive)

        Returns:
            Dictionary with SRMR score
        """
        # Ensure mono
        audio = self._ensure_mono(audio)

        # Resample if needed
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        if self._cal_srmr is not None:
            srmr_score = self._cal_srmr(
                audio,
                self.score_rate,
                n_cochlear_filters=self.n_cochlear_filters,
                low_freq=self.low_freq,
                min_cf=self.min_cf,
                max_cf=self.max_cf,
                fast=self.fast,
                norm=self.norm,
            )[0]
        else:
            # Basic fallback computation
            srmr_score = self._compute_basic_srmr(audio, self.score_rate)

        return {"srmr": float(srmr_score)}

    def _compute_basic_srmr(self, audio: np.ndarray, sample_rate: int) -> float:
        """
        Basic SRMR computation fallback.

        This is a simplified version. For full accuracy, use VyvoData.
        """
        try:
            import scipy.signal as signal

            # Basic modulation spectrum analysis
            # Frame the signal
            frame_length = int(0.032 * sample_rate)  # 32ms
            hop_length = int(0.004 * sample_rate)  # 4ms

            # Compute envelope
            analytic = signal.hilbert(audio)
            envelope = np.abs(analytic)

            # Compute modulation spectrum
            frames = []
            for i in range(0, len(envelope) - frame_length, hop_length):
                frame = envelope[i : i + frame_length]
                # Apply window
                frame = frame * np.hanning(len(frame))
                # FFT
                fft = np.abs(np.fft.rfft(frame))
                frames.append(fft)

            if not frames:
                return 0.0

            frames = np.array(frames)
            mean_spectrum = np.mean(frames, axis=0)

            # Compute ratio of low to high modulation frequencies
            freqs = np.fft.rfftfreq(frame_length, 1 / sample_rate)

            # Low modulation (4-8 Hz) - speech
            low_mask = (freqs >= 4) & (freqs <= 8)
            # High modulation (>20 Hz) - reverberation/noise
            high_mask = freqs > 20

            low_energy = np.sum(mean_spectrum[low_mask] ** 2) + 1e-10
            high_energy = np.sum(mean_spectrum[high_mask] ** 2) + 1e-10

            srmr = 10 * np.log10(low_energy / high_energy)

            return float(srmr)

        except Exception:
            return 0.0


def compute_srmr(
    audio: np.ndarray,
    sample_rate: int,
) -> Dict[str, Any]:
    """
    Convenience function to compute SRMR.

    Args:
        audio: Audio signal
        sample_rate: Sample rate

    Returns:
        Dictionary with SRMR score
    """
    metric = SRMR()
    return metric(audio, sample_rate)
