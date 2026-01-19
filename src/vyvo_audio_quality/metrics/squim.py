"""SQUIM - Speech Quality and Intelligibility Measures."""

from typing import Any, Dict, Optional

import numpy as np
import torch

from vyvo_audio_quality.core.base import MetricBase


class SQUIM(MetricBase):
    """
    SQUIM (Speech Quality and Intelligibility Measures) metric.

    Uses torchaudio's SQUIM models for non-intrusive quality assessment.
    Supports both objective (requires reference) and subjective (no reference) modes.

    Attributes:
        score_rate: Required sample rate (16000 Hz)
        intrusive: Depends on mode (subjective=False, objective=True)

    Returns:
        Subjective mode:
            - stoi: Short-Time Objective Intelligibility estimate
            - pesq: PESQ estimate
            - si_sdr: Scale-Invariant SDR estimate

        Objective mode:
            - stoi: STOI score
            - pesq: PESQ score
            - si_sdr: SI-SDR score
    """

    def __init__(
        self,
        device: str = "auto",
        mode: str = "subjective",
    ):
        """
        Initialize SQUIM metric.

        Args:
            device: Compute device ("auto", "cuda", "cpu")
            mode: "subjective" (no reference) or "objective" (reference required)
        """
        self.mode = mode
        super().__init__(
            name="SQUIM",
            intrusive=(mode == "objective"),
            score_rate=16000,
            device=device,
        )

    def load_model(self) -> None:
        """Load the SQUIM model from torchaudio."""
        try:
            from torchaudio.pipelines import (
                SQUIM_SUBJECTIVE,
                SQUIM_OBJECTIVE,
            )

            if self.mode == "subjective":
                bundle = SQUIM_SUBJECTIVE
            else:
                bundle = SQUIM_OBJECTIVE

            self.model = bundle.get_model().to(self._device)
            self.model.eval()

        except ImportError:
            raise ImportError(
                "torchaudio >= 2.1.0 is required for SQUIM. "
                "Install with: pip install torchaudio>=2.1.0"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load SQUIM model: {e}")

    @torch.no_grad()
    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute SQUIM scores for audio.

        Args:
            audio: Audio signal (1D numpy array)
            sample_rate: Sample rate of input audio
            reference: Reference audio (required for objective mode)

        Returns:
            Dictionary with SQUIM scores
        """
        # Ensure mono
        audio = self._ensure_mono(audio)

        # Resample if needed
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self._device)

        if self.mode == "subjective":
            stoi, pesq, si_sdr = self.model(audio_tensor)
            return {
                "stoi": float(stoi.item()),
                "pesq": float(pesq.item()),
                "si_sdr": float(si_sdr.item()),
            }
        else:
            # Objective mode requires reference
            if reference is None:
                raise ValueError("Reference audio required for objective mode")

            reference = self._ensure_mono(reference)
            if sample_rate != self.score_rate:
                reference = self._resample(reference, sample_rate, self.score_rate)

            ref_tensor = torch.from_numpy(reference).float().unsqueeze(0).to(self._device)

            stoi, pesq, si_sdr = self.model(audio_tensor, ref_tensor)
            return {
                "stoi": float(stoi.item()),
                "pesq": float(pesq.item()),
                "si_sdr": float(si_sdr.item()),
            }


def compute_squim(
    audio: np.ndarray,
    sample_rate: int,
    reference: Optional[np.ndarray] = None,
    device: str = "auto",
    mode: str = "subjective",
) -> Dict[str, Any]:
    """
    Convenience function to compute SQUIM scores.

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        reference: Reference audio (for objective mode)
        device: Compute device
        mode: "subjective" or "objective"

    Returns:
        Dictionary with SQUIM scores
    """
    metric = SQUIM(device=device, mode=mode)
    return metric(audio, sample_rate, reference)
