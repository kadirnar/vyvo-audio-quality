"""Audio loading and processing utilities."""

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch

from vyvo_audio_quality.utils.audio_utils import resample_audio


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
            audio = resample_audio(audio, sr, self.target_sr)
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
            audio = resample_audio(audio, sr, self.target_sr)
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
            audio = resample_audio(audio, sr, self.target_sr)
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
            audio = resample_audio(audio, sample_rate, self.target_sr)
            sample_rate = self.target_sr

        return audio, sample_rate

    def _process_tensor(
        self, audio: torch.Tensor, sample_rate: int
    ) -> Tuple[np.ndarray, int]:
        """Process torch tensor."""
        audio = audio.float().numpy()
        return self._process_array(audio, sample_rate)


class AudioProcessor:
    """
    Audio processing utilities for normalization, resampling, and preprocessing.
    """

    def __init__(self, target_sr: int = 16000):
        """
        Initialize the audio processor.

        Args:
            target_sr: Default target sample rate
        """
        self.target_sr = target_sr

    def resample(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: Optional[int] = None,
    ) -> np.ndarray:
        """
        Resample audio to target sample rate.

        Args:
            audio: Input audio array
            orig_sr: Original sample rate
            target_sr: Target sample rate (default: self.target_sr)

        Returns:
            Resampled audio array
        """
        target_sr = target_sr or self.target_sr
        return resample_audio(audio, orig_sr, target_sr)

    def to_mono(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert stereo audio to mono.

        Args:
            audio: Input audio (1D or 2D array)

        Returns:
            Mono audio array
        """
        if audio.ndim == 1:
            return audio

        # Handle both (channels, samples) and (samples, channels) formats
        if audio.shape[0] <= 2:
            return audio.mean(axis=0)
        else:
            return audio.mean(axis=1)

    def normalize(
        self,
        audio: np.ndarray,
        target_db: float = -20.0,
        headroom_db: float = 1.0,
    ) -> np.ndarray:
        """
        Normalize audio to target loudness.

        Args:
            audio: Input audio array
            target_db: Target loudness in dB
            headroom_db: Headroom to prevent clipping

        Returns:
            Normalized audio array
        """
        # Calculate current RMS
        rms = np.sqrt(np.mean(audio**2))
        if rms < 1e-10:
            return audio

        # Convert to dB
        current_db = 20 * np.log10(rms)

        # Calculate gain
        gain_db = target_db - current_db
        gain = 10 ** (gain_db / 20)

        # Apply gain
        normalized = audio * gain

        # Prevent clipping
        max_val = np.abs(normalized).max()
        max_allowed = 10 ** (-headroom_db / 20)
        if max_val > max_allowed:
            normalized = normalized * (max_allowed / max_val)

        return normalized

    def trim_silence(
        self,
        audio: np.ndarray,
        sample_rate: int,
        threshold_db: float = -40.0,
        min_silence_ms: int = 100,
    ) -> Tuple[np.ndarray, int, int]:
        """
        Trim silence from beginning and end of audio.

        Args:
            audio: Input audio array
            sample_rate: Sample rate
            threshold_db: Silence threshold in dB
            min_silence_ms: Minimum silence duration in ms

        Returns:
            Tuple of (trimmed_audio, start_sample, end_sample)
        """
        # Convert threshold to linear
        threshold = 10 ** (threshold_db / 20)

        # Calculate frame-wise energy
        frame_length = int(sample_rate * min_silence_ms / 1000)
        hop_length = frame_length // 2

        # Compute energy
        energy = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i : i + frame_length]
            frame_energy = np.sqrt(np.mean(frame**2))
            energy.append(frame_energy)

        energy = np.array(energy)

        # Find non-silent regions
        non_silent = energy > threshold
        non_silent_indices = np.where(non_silent)[0]

        if len(non_silent_indices) == 0:
            return audio, 0, len(audio)

        # Get start and end
        start_frame = non_silent_indices[0]
        end_frame = non_silent_indices[-1] + 1

        start_sample = start_frame * hop_length
        end_sample = min(end_frame * hop_length + frame_length, len(audio))

        return audio[start_sample:end_sample], start_sample, end_sample

    def pad_or_trim(
        self,
        audio: np.ndarray,
        target_length: int,
        pad_value: float = 0.0,
    ) -> np.ndarray:
        """
        Pad or trim audio to target length.

        Args:
            audio: Input audio array
            target_length: Target length in samples
            pad_value: Value to use for padding

        Returns:
            Audio array of exact target length
        """
        if len(audio) == target_length:
            return audio

        if len(audio) > target_length:
            return audio[:target_length]

        # Pad
        padded = np.full(target_length, pad_value, dtype=audio.dtype)
        padded[: len(audio)] = audio
        return padded

    def compute_rms(self, audio: np.ndarray) -> float:
        """Compute RMS energy of audio."""
        return float(np.sqrt(np.mean(audio**2)))

    def compute_peak(self, audio: np.ndarray) -> float:
        """Compute peak amplitude of audio."""
        return float(np.abs(audio).max())

    def compute_duration(self, audio: np.ndarray, sample_rate: int) -> float:
        """Compute duration in seconds."""
        return len(audio) / sample_rate
