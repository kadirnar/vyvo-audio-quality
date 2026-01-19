"""VAD - Voice Activity Detection."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from vyvo_audio_quality.core.base import MetricBase


class VAD(MetricBase):
    """
    VAD (Voice Activity Detection) using Silero VAD.

    Detects speech segments in audio with high accuracy.
    Useful for preprocessing before quality assessment.

    Attributes:
        score_rate: Required sample rate (16000 Hz)
        intrusive: False (no reference needed)

    Returns:
        Dictionary with:
            - speech_ratio: Ratio of speech to total duration
            - speech_segments: List of (start, end) tuples in seconds
            - total_speech_duration: Total speech duration in seconds
            - num_segments: Number of speech segments
    """

    def __init__(
        self,
        device: str = "auto",
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
    ):
        """
        Initialize VAD metric.

        Args:
            device: Compute device ("auto", "cuda", "cpu")
            threshold: Speech probability threshold (0-1)
            min_speech_duration_ms: Minimum speech segment duration
            min_silence_duration_ms: Minimum silence duration between segments
        """
        super().__init__(
            name="VAD",
            intrusive=False,
            score_rate=16000,
            device=device,
        )
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms

    def load_model(self) -> None:
        """Load Silero VAD model."""
        try:
            self.model, self.utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self.model = self.model.to(self._device)

            # Get utility functions
            (
                self.get_speech_timestamps,
                self.save_audio,
                self.read_audio,
                self.VADIterator,
                self.collect_chunks,
            ) = self.utils

        except Exception as e:
            raise RuntimeError(f"Failed to load Silero VAD: {e}")

    @torch.no_grad()
    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute VAD for audio.

        Args:
            audio: Audio signal (1D numpy array)
            sample_rate: Sample rate of input audio
            reference: Not used

        Returns:
            Dictionary with VAD results
        """
        # Ensure mono
        audio = self._ensure_mono(audio)

        # Resample if needed
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float()

        # Get speech timestamps
        speech_timestamps = self.get_speech_timestamps(
            audio_tensor,
            self.model,
            sampling_rate=self.score_rate,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
        )

        # Calculate metrics
        total_duration = len(audio) / self.score_rate
        speech_segments = []
        total_speech_duration = 0.0

        for segment in speech_timestamps:
            start_sec = segment["start"] / self.score_rate
            end_sec = segment["end"] / self.score_rate
            speech_segments.append((start_sec, end_sec))
            total_speech_duration += end_sec - start_sec

        speech_ratio = total_speech_duration / total_duration if total_duration > 0 else 0.0

        return {
            "speech_ratio": float(speech_ratio),
            "speech_segments": speech_segments,
            "total_speech_duration": float(total_speech_duration),
            "total_duration": float(total_duration),
            "num_segments": len(speech_segments),
        }

    def get_speech_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
        """
        Extract only speech portions from audio.

        Args:
            audio: Audio signal
            sample_rate: Sample rate

        Returns:
            Tuple of (speech_audio, segments)
        """
        if not self._is_loaded:
            self.load_model()
            self._is_loaded = True

        # Ensure mono and resample
        audio = self._ensure_mono(audio)
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        # Get VAD results
        results = self.compute(audio, self.score_rate)
        segments = results["speech_segments"]

        # Extract speech portions
        speech_chunks = []
        for start, end in segments:
            start_sample = int(start * self.score_rate)
            end_sample = int(end * self.score_rate)
            speech_chunks.append(audio[start_sample:end_sample])

        if speech_chunks:
            speech_audio = np.concatenate(speech_chunks)
        else:
            speech_audio = np.array([], dtype=audio.dtype)

        return speech_audio, segments


def compute_vad(
    audio: np.ndarray,
    sample_rate: int,
    threshold: float = 0.5,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Convenience function to compute VAD.

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        threshold: Speech probability threshold
        device: Compute device

    Returns:
        Dictionary with VAD results
    """
    metric = VAD(device=device, threshold=threshold)
    return metric(audio, sample_rate)
