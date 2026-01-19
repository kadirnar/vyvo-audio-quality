"""Unified audio loading utilities."""

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio


class AudioLoader:
    """
    Unified audio loader supporting multiple input formats.

    Supports:
        - File paths (str, Path)
        - NumPy arrays
        - Torch tensors
        - HuggingFace dataset audio dicts
        - Torchaudio/torchcodec decoders
    """

    def __init__(self, target_sr: int = 16000):
        """
        Initialize the audio loader.

        Args:
            target_sr: Target sample rate for output audio
        """
        self.target_sr = target_sr

    def load(
        self,
        audio_input: Union[str, Path, np.ndarray, torch.Tensor, dict],
        sample_rate: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio from various input formats.

        Args:
            audio_input: Audio input (file path, array, tensor, or dict)
            sample_rate: Sample rate (required for arrays without metadata)

        Returns:
            Tuple of (audio_array, sample_rate)

        Raises:
            TypeError: If input format is not supported
            FileNotFoundError: If audio file doesn't exist
        """
        # File path
        if isinstance(audio_input, (str, Path)):
            return self._load_file(audio_input)

        # NumPy array
        if isinstance(audio_input, np.ndarray):
            sr = sample_rate or self.target_sr
            return self._process_array(audio_input, sr)

        # Torch tensor
        if isinstance(audio_input, torch.Tensor):
            sr = sample_rate or self.target_sr
            return self._process_tensor(audio_input, sr)

        # HuggingFace dataset audio dict
        if isinstance(audio_input, dict):
            return self._load_dict(audio_input)

        # Torchaudio/torchcodec decoder
        if hasattr(audio_input, "get_all_samples"):
            return self._load_decoder(audio_input)

        raise TypeError(f"Unsupported audio input type: {type(audio_input)}")

    def _load_file(self, path: Union[str, Path]) -> Tuple[np.ndarray, int]:
        """Load audio from file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio, sr = sf.read(str(path), always_2d=False)

        # Convert to mono if stereo
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        # Resample if needed
        if sr != self.target_sr:
            audio = self._resample(audio, sr, self.target_sr)
            sr = self.target_sr

        return audio.astype(np.float32), sr

    def _load_dict(self, audio_dict: dict) -> Tuple[np.ndarray, int]:
        """Load audio from HuggingFace dataset dict format."""
        if "array" in audio_dict:
            audio = np.array(audio_dict["array"], dtype=np.float32)
            sr = audio_dict.get("sampling_rate", self.target_sr)
        elif "path" in audio_dict:
            return self._load_file(audio_dict["path"])
        else:
            raise ValueError("Invalid audio dict format")

        # Convert to mono
        if audio.ndim == 2:
            audio = audio.mean(axis=0 if audio.shape[0] <= 2 else 1)

        # Resample if needed
        if sr != self.target_sr:
            audio = self._resample(audio, sr, self.target_sr)
            sr = self.target_sr

        return audio, sr

    def _load_decoder(self, decoder) -> Tuple[np.ndarray, int]:
        """Load audio from torchaudio/torchcodec decoder."""
        samples = decoder.get_all_samples()
        audio = samples.data.float().numpy()
        sr = samples.sample_rate

        # Convert to mono
        if audio.ndim == 2:
            audio = audio.mean(axis=0)

        # Resample if needed
        if sr != self.target_sr:
            audio = self._resample(audio, sr, self.target_sr)
            sr = self.target_sr

        return audio.astype(np.float32), sr

    def _process_array(
        self, audio: np.ndarray, sample_rate: int
    ) -> Tuple[np.ndarray, int]:
        """Process numpy array."""
        audio = audio.astype(np.float32)

        # Convert to mono
        if audio.ndim == 2:
            audio = audio.mean(axis=0 if audio.shape[0] <= 2 else 1)

        # Resample if needed
        if sample_rate != self.target_sr:
            audio = self._resample(audio, sample_rate, self.target_sr)
            sample_rate = self.target_sr

        return audio, sample_rate

    def _process_tensor(
        self, audio: torch.Tensor, sample_rate: int
    ) -> Tuple[np.ndarray, int]:
        """Process torch tensor."""
        audio = audio.float().numpy()
        return self._process_array(audio, sample_rate)

    def _resample(
        self, audio: np.ndarray, orig_sr: int, target_sr: int
    ) -> np.ndarray:
        """Resample audio using torchaudio."""
        audio_tensor = torch.from_numpy(audio).float()
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        resampled = torchaudio.functional.resample(audio_tensor, orig_sr, target_sr)
        return resampled.squeeze(0).numpy()


def load_audio(
    audio_input: Union[str, Path, np.ndarray, torch.Tensor, dict],
    target_sr: int = 16000,
    sample_rate: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Convenience function to load audio.

    Args:
        audio_input: Audio input (file path, array, tensor, or dict)
        target_sr: Target sample rate
        sample_rate: Input sample rate (for arrays without metadata)

    Returns:
        Tuple of (audio_array, sample_rate)
    """
    loader = AudioLoader(target_sr=target_sr)
    return loader.load(audio_input, sample_rate)
