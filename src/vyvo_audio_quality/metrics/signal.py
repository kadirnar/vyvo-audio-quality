"""Signal-based audio quality metrics."""

from typing import Any, Dict, Optional

import numpy as np

from vyvo_audio_quality.core.base import MetricBase


class SNR(MetricBase):
    """
    SNR (Signal-to-Noise Ratio) metric.

    Computes the ratio of signal power to noise power.
    Requires both test and reference signals.

    Attributes:
        intrusive: True (requires reference)
    """

    def __init__(self):
        super().__init__(
            name="SNR",
            intrusive=True,
            score_rate=None,
            device="cpu",
        )

    def load_model(self) -> None:
        """No model needed for SNR."""
        pass

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute SNR between test and reference audio.

        Args:
            audio: Test audio signal
            sample_rate: Sample rate
            reference: Reference (clean) audio signal

        Returns:
            Dictionary with SNR in dB
        """
        if reference is None:
            raise ValueError("SNR requires reference audio")

        audio = self._ensure_mono(audio)
        reference = self._ensure_mono(reference)

        # Ensure same length
        min_len = min(len(audio), len(reference))
        audio = audio[:min_len]
        reference = reference[:min_len]

        # Remove DC offset
        audio = audio - audio.mean()
        reference = reference - reference.mean()

        # Scale to same dynamic range
        if np.max(np.abs(audio)) > 0:
            audio = audio * (np.max(np.abs(reference)) / np.max(np.abs(audio)))

        # Compute SNR
        noise = reference - audio
        snr_db = 10 * np.log10(
            np.sum(reference**2) / (np.sum(noise**2) + 1e-10)
        )

        return {"snr_db": float(snr_db)}


class SSNR(MetricBase):
    """
    SSNR (Segmental Signal-to-Noise Ratio) metric.

    Computes SNR over short segments and averages.
    More robust to local variations than global SNR.

    Attributes:
        intrusive: True (requires reference)
    """

    def __init__(self, frame_length_ms: float = 30.0, frame_shift_ms: float = 10.0):
        """
        Initialize SSNR metric.

        Args:
            frame_length_ms: Frame length in milliseconds
            frame_shift_ms: Frame shift in milliseconds
        """
        super().__init__(
            name="SSNR",
            intrusive=True,
            score_rate=None,
            device="cpu",
        )
        self.frame_length_ms = frame_length_ms
        self.frame_shift_ms = frame_shift_ms

    def load_model(self) -> None:
        """No model needed for SSNR."""
        pass

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute SSNR between test and reference audio.

        Args:
            audio: Test audio signal
            sample_rate: Sample rate
            reference: Reference (clean) audio signal

        Returns:
            Dictionary with SSNR metrics
        """
        if reference is None:
            raise ValueError("SSNR requires reference audio")

        audio = self._ensure_mono(audio)
        reference = self._ensure_mono(reference)

        # Ensure same length
        min_len = min(len(audio), len(reference))
        audio = audio[:min_len]
        reference = reference[:min_len]

        # Frame parameters
        frame_length = int(sample_rate * self.frame_length_ms / 1000)
        frame_shift = int(sample_rate * self.frame_shift_ms / 1000)

        # Compute noise
        noise = reference - audio

        # Segmental SNR
        seg_snrs = []
        for start in range(0, len(audio) - frame_length, frame_shift):
            end = start + frame_length
            ref_frame = reference[start:end]
            noise_frame = noise[start:end]

            ref_energy = np.sum(ref_frame**2)
            noise_energy = np.sum(noise_frame**2)

            # Skip silent frames
            if ref_energy < 1e-10:
                continue

            seg_snr = 10 * np.log10(ref_energy / (noise_energy + 1e-10))
            # Clip to reasonable range
            seg_snr = np.clip(seg_snr, -10, 35)
            seg_snrs.append(seg_snr)

        if not seg_snrs:
            return {"ssnr_db": 0.0, "num_frames": 0}

        return {
            "ssnr_db": float(np.mean(seg_snrs)),
            "ssnr_std": float(np.std(seg_snrs)),
            "num_frames": len(seg_snrs),
        }


class SISDR(MetricBase):
    """
    SI-SDR (Scale-Invariant Signal-to-Distortion Ratio) metric.

    A scale-invariant measure commonly used in source separation.
    Higher is better.

    Attributes:
        intrusive: True (requires reference)
    """

    def __init__(self):
        super().__init__(
            name="SI-SDR",
            intrusive=True,
            score_rate=None,
            device="cpu",
        )

    def load_model(self) -> None:
        """No model needed for SI-SDR."""
        pass

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute SI-SDR between test and reference audio.

        Args:
            audio: Test (estimated) audio signal
            sample_rate: Sample rate
            reference: Reference (clean) audio signal

        Returns:
            Dictionary with SI-SDR in dB
        """
        if reference is None:
            raise ValueError("SI-SDR requires reference audio")

        audio = self._ensure_mono(audio).astype(np.float64)
        reference = self._ensure_mono(reference).astype(np.float64)

        # Ensure same length
        min_len = min(len(audio), len(reference))
        audio = audio[:min_len]
        reference = reference[:min_len]

        # Remove mean
        audio = audio - audio.mean()
        reference = reference - reference.mean()

        # SI-SDR computation
        # s_target = <s', s> / ||s||^2 * s
        dot = np.sum(audio * reference)
        s_target_energy = np.sum(reference**2)

        if s_target_energy < 1e-10:
            return {"si_sdr_db": float("-inf")}

        proj = dot * reference / s_target_energy
        noise = audio - proj

        si_sdr = 10 * np.log10(
            np.sum(proj**2) / (np.sum(noise**2) + 1e-10)
        )

        return {"si_sdr_db": float(si_sdr)}


def compute_snr(
    audio: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
) -> Dict[str, Any]:
    """Convenience function for SNR."""
    metric = SNR()
    return metric(audio, sample_rate, reference)


def compute_ssnr(
    audio: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
) -> Dict[str, Any]:
    """Convenience function for SSNR."""
    metric = SSNR()
    return metric(audio, sample_rate, reference)


def compute_sisdr(
    audio: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
) -> Dict[str, Any]:
    """Convenience function for SI-SDR."""
    metric = SISDR()
    return metric(audio, sample_rate, reference)
