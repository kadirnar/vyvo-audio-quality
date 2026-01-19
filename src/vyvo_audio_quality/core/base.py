"""Base classes for audio quality metrics."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from vyvo_audio_quality.core.device import get_device


class MetricBase(ABC):
    """
    Abstract base class for all audio quality metrics.

    All metrics should inherit from this class and implement
    the required methods.

    Attributes:
        name: Human-readable name of the metric
        intrusive: Whether the metric requires a reference signal
        score_rate: Required sample rate for scoring (None = any rate)
        device: Compute device (cpu/cuda)
        model: Loaded model (if applicable)
    """

    def __init__(
        self,
        name: str,
        intrusive: bool = False,
        score_rate: Optional[int] = None,
        device: str = "auto",
    ):
        """
        Initialize the metric.

        Args:
            name: Name of the metric
            intrusive: True if reference audio is required
            score_rate: Required sample rate (None for any)
            device: Device preference ("auto", "cuda", "cpu")
        """
        self.name = name
        self.intrusive = intrusive
        self.score_rate = score_rate
        self._device_preference = device
        self._device = get_device(device)
        self.model = None
        self._is_loaded = False

    @property
    def device(self) -> torch.device:
        """Get the compute device."""
        return self._device

    @device.setter
    def device(self, value: Union[str, torch.device]):
        """Set the compute device."""
        if isinstance(value, str):
            self._device = get_device(value)
        else:
            self._device = value

    @abstractmethod
    def load_model(self) -> None:
        """
        Load the metric's model.

        This method should be implemented by subclasses to load
        any required models or weights.
        """
        pass

    @abstractmethod
    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute the metric for given audio.

        Args:
            audio: Audio signal as numpy array (1D or 2D)
            sample_rate: Sample rate of the audio
            reference: Reference audio (required if intrusive=True)

        Returns:
            Dictionary containing metric scores

        Raises:
            ValueError: If reference is required but not provided
        """
        pass

    def __call__(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Make the metric callable.

        Automatically loads model on first call if not loaded.
        """
        if not self._is_loaded:
            self.load_model()
            self._is_loaded = True

        if self.intrusive and reference is None:
            raise ValueError(
                f"Metric '{self.name}' is intrusive and requires reference audio."
            )

        return self.compute(audio, sample_rate, reference)

    def _ensure_mono(self, audio: np.ndarray) -> np.ndarray:
        """Convert audio to mono if stereo."""
        if audio.ndim == 2:
            return audio.mean(axis=0) if audio.shape[0] == 2 else audio.mean(axis=1)
        return audio

    def _resample(
        self, audio: np.ndarray, orig_sr: int, target_sr: int
    ) -> np.ndarray:
        """Resample audio to target sample rate."""
        if orig_sr == target_sr:
            return audio

        import torchaudio

        audio_tensor = torch.from_numpy(audio).float()
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        resampled = torchaudio.functional.resample(audio_tensor, orig_sr, target_sr)
        return resampled.squeeze(0).numpy()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name='{self.name}', "
            f"intrusive={self.intrusive}, "
            f"device='{self._device}')"
        )
