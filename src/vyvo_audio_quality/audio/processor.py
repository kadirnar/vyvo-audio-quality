"""Audio processing utilities."""

from typing import Optional, Tuple

import numpy as np
import torch
import torchaudio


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

        if orig_sr == target_sr:
            return audio

        audio_tensor = torch.from_numpy(audio).float()
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        resampled = torchaudio.functional.resample(audio_tensor, orig_sr, target_sr)
        return resampled.squeeze(0).numpy()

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
