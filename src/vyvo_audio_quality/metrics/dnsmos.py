"""DNSMOS - Deep Noise Suppression Mean Opinion Score."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import librosa

from vyvo_audio_quality.core.base import MetricBase


class DNSMOS(MetricBase):
    """
    DNSMOS (Deep Noise Suppression MOS) metric.

    Microsoft's DNSMOS predicts speech quality using ONNX models.
    Runs on CPU for efficiency.

    Attributes:
        score_rate: Required sample rate (16000 Hz)
        intrusive: False (no reference needed)

    Returns:
        Dictionary with scores:
            - OVRL: Overall quality (1-5)
            - SIG: Signal quality
            - BAK: Background noise quality
            - P808_MOS: ITU-T P.808 MOS prediction
    """

    SAMPLING_RATE = 16000
    INPUT_LENGTH = 9.01

    def __init__(self, device: str = "cpu", model_dir: Optional[str] = None):
        """
        Initialize DNSMOS metric.

        Args:
            device: Compute device (DNSMOS uses CPU via ONNX)
            model_dir: Directory containing ONNX models
        """
        super().__init__(
            name="DNSMOS",
            intrusive=False,
            score_rate=16000,
            device="cpu",  # DNSMOS always uses CPU (ONNX)
        )
        self.model_dir = model_dir
        self._onnx_sess = None
        self._p808_onnx_sess = None

    def load_model(self) -> None:
        """Load the DNSMOS ONNX models."""
        try:
            import onnxruntime as ort

            if self.model_dir is None:
                # Try VyvoData's default path
                try:
                    import vyvodata

                    vyvodata_path = Path(vyvodata.__file__).parent
                    self.model_dir = str(
                        vyvodata_path / "tools/speechscore/scores/dnsmos/DNSMOS"
                    )
                except ImportError:
                    raise ImportError(
                        "VyvoData is required for DNSMOS metric. "
                        "Install with: pip install git+https://github.com/Vyvo-Labs/VyvoData.git"
                    )

            primary_model_path = os.path.join(self.model_dir, "sig_bak_ovr.onnx")
            p808_model_path = os.path.join(self.model_dir, "model_v8.onnx")

            if not os.path.exists(primary_model_path):
                raise FileNotFoundError(f"DNSMOS model not found: {primary_model_path}")

            self._onnx_sess = ort.InferenceSession(primary_model_path)
            self._p808_onnx_sess = ort.InferenceSession(p808_model_path)

        except ImportError:
            raise ImportError(
                "onnxruntime is required for DNSMOS. Install with: pip install onnxruntime"
            )

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute DNSMOS scores for audio.

        Args:
            audio: Audio signal (1D numpy array)
            sample_rate: Sample rate of input audio
            reference: Not used (DNSMOS is non-intrusive)

        Returns:
            Dictionary with DNSMOS scores
        """
        # Ensure mono
        audio = self._ensure_mono(audio)

        # Resample to 16kHz if needed
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        return self._cal_mos(audio, self.score_rate)

    def _audio_melspec(
        self,
        audio: np.ndarray,
        n_mels: int = 120,
        frame_size: int = 320,
        hop_length: int = 160,
        sr: int = 16000,
        to_db: bool = True,
    ) -> np.ndarray:
        """Compute mel spectrogram."""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=frame_size + 1, hop_length=hop_length, n_mels=n_mels
        )
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T

    def _get_polyfit_val(self, sig: float, bak: float, ovr: float):
        """Apply polynomial fitting for score calibration."""
        p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

        return p_sig(sig), p_bak(bak), p_ovr(ovr)

    def _cal_mos(self, audio: np.ndarray, sampling_rate: int) -> Dict[str, float]:
        """Calculate MOS scores."""
        fs = sampling_rate
        len_samples = int(self.INPUT_LENGTH * fs)

        # Pad audio if too short
        while len(audio) < len_samples:
            audio = np.append(audio, audio)

        num_hops = int(np.floor(len(audio) / fs) - self.INPUT_LENGTH) + 1
        hop_len_samples = fs

        predicted_mos_sig_seg = []
        predicted_mos_bak_seg = []
        predicted_mos_ovr_seg = []
        predicted_p808_mos = []

        for idx in range(num_hops):
            audio_seg = audio[
                int(idx * hop_len_samples) : int((idx + self.INPUT_LENGTH) * hop_len_samples)
            ]
            if len(audio_seg) < len_samples:
                continue

            input_features = np.array(audio_seg).astype("float32")[np.newaxis, :]
            p808_input_features = np.array(
                self._audio_melspec(audio=audio_seg[:-160])
            ).astype("float32")[np.newaxis, :, :]

            oi = {"input_1": input_features}
            p808_oi = {"input_1": p808_input_features}

            p808_mos = self._p808_onnx_sess.run(None, p808_oi)[0][0][0]
            mos_sig_raw, mos_bak_raw, mos_ovr_raw = self._onnx_sess.run(None, oi)[0][0]
            mos_sig, mos_bak, mos_ovr = self._get_polyfit_val(
                mos_sig_raw, mos_bak_raw, mos_ovr_raw
            )

            predicted_mos_sig_seg.append(mos_sig)
            predicted_mos_bak_seg.append(mos_bak)
            predicted_mos_ovr_seg.append(mos_ovr)
            predicted_p808_mos.append(p808_mos)

        return {
            "OVRL": float(np.mean(predicted_mos_ovr_seg)),
            "SIG": float(np.mean(predicted_mos_sig_seg)),
            "BAK": float(np.mean(predicted_mos_bak_seg)),
            "P808_MOS": float(np.mean(predicted_p808_mos)),
        }


def compute_dnsmos(
    audio: np.ndarray,
    sample_rate: int,
) -> Dict[str, Any]:
    """
    Convenience function to compute DNSMOS scores.

    Args:
        audio: Audio signal
        sample_rate: Sample rate

    Returns:
        Dictionary with DNSMOS scores
    """
    metric = DNSMOS()
    return metric(audio, sample_rate)
