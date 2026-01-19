"""AST Classifier - Audio Spectrogram Transformer for Music/Speech Classification."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from vyvo_audio_quality.core.base import MetricBase


class ASTClassifier(MetricBase):
    """
    AST (Audio Spectrogram Transformer) Classifier.

    Classifies audio segments as music or speech.
    Useful for filtering music from speech datasets.

    Attributes:
        score_rate: Required sample rate (16000 Hz)
        intrusive: False (no reference needed)

    Returns:
        Dictionary with:
            - music_score: Music probability (0-1)
            - speech_score: Speech probability (0-1)
            - is_music: Boolean indicating if music is dominant
            - classification: "music" or "speech"
    """

    def __init__(
        self,
        device: str = "auto",
        model_name: str = "Vyvo-Research/AST-Music-Classifier-1K",
        segment_duration: float = 1.0,
        batch_size: int = 16,
    ):
        """
        Initialize AST Classifier.

        Args:
            device: Compute device ("auto", "cuda", "cpu")
            model_name: HuggingFace model name
            segment_duration: Duration of each segment in seconds
            batch_size: Batch size for inference
        """
        super().__init__(
            name="ASTClassifier",
            intrusive=False,
            score_rate=16000,
            device=device,
        )
        self.model_name = model_name
        self.segment_duration = segment_duration
        self.batch_size = batch_size
        self.feature_extractor = None

    def load_model(self) -> None:
        """Load the AST model from HuggingFace."""
        try:
            from transformers import (
                AutoModelForAudioClassification,
                AutoFeatureExtractor,
            )

            self.model = AutoModelForAudioClassification.from_pretrained(
                self.model_name
            )
            self.model.to(self._device)
            self.model.eval()

            self.feature_extractor = AutoFeatureExtractor.from_pretrained(
                self.model_name
            )

        except ImportError:
            raise ImportError(
                "transformers is required for AST Classifier. "
                "Install with: pip install transformers"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load AST model: {e}")

    @torch.no_grad()
    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Classify audio as music or speech.

        Args:
            audio: Audio signal (1D numpy array)
            sample_rate: Sample rate of input audio
            reference: Not used

        Returns:
            Dictionary with classification results
        """
        # Ensure mono
        audio = self._ensure_mono(audio)

        # Resample if needed
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        # Get segment scores
        segment_results = self._classify_segments(audio)

        # Aggregate results
        if not segment_results:
            return {
                "music_score": 0.0,
                "speech_score": 1.0,
                "is_music": False,
                "classification": "speech",
                "segment_scores": [],
            }

        music_scores = [r[2] for r in segment_results]
        speech_scores = [r[3] for r in segment_results]

        avg_music = float(np.mean(music_scores))
        avg_speech = float(np.mean(speech_scores))

        return {
            "music_score": avg_music,
            "speech_score": avg_speech,
            "is_music": avg_music > avg_speech,
            "classification": "music" if avg_music > avg_speech else "speech",
            "segment_scores": segment_results,
        }

    def _classify_segments(
        self, audio: np.ndarray
    ) -> List[Tuple[float, float, float, float]]:
        """
        Classify audio segments.

        Returns:
            List of (start_time, end_time, music_score, speech_score) tuples
        """
        segment_samples = int(self.segment_duration * self.score_rate)
        total_samples = len(audio)

        segments_data = []
        segment_times = []

        # Prepare segments
        for start in range(0, total_samples, segment_samples):
            end = min(start + segment_samples, total_samples)
            segment = audio[start:end]

            # Pad if needed
            if len(segment) < segment_samples:
                padded = np.zeros(segment_samples, dtype=audio.dtype)
                padded[: len(segment)] = segment
                segment = padded

            segments_data.append(segment)
            segment_times.append((start / self.score_rate, end / self.score_rate))

        results = []

        # Process in batches
        for i in range(0, len(segments_data), self.batch_size):
            batch = segments_data[i : i + self.batch_size]
            batch_times = segment_times[i : i + self.batch_size]

            inputs = self.feature_extractor(
                batch,
                sampling_rate=self.score_rate,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

            # Label 0 = music, Label 1 = speech (common convention)
            for j, (start_time, end_time) in enumerate(batch_times):
                music_score = probs[j][0].item()
                speech_score = probs[j][1].item()
                results.append((start_time, end_time, music_score, speech_score))

        return results

    def get_music_segments(
        self,
        audio: np.ndarray,
        sample_rate: int,
        music_threshold: float = 0.5,
    ) -> List[Tuple[float, float]]:
        """
        Get time segments that are classified as music.

        Args:
            audio: Audio signal
            sample_rate: Sample rate
            music_threshold: Threshold for music classification

        Returns:
            List of (start, end) tuples for music segments
        """
        if not self._is_loaded:
            self.load_model()
            self._is_loaded = True

        # Ensure mono and resample
        audio = self._ensure_mono(audio)
        if sample_rate != self.score_rate:
            audio = self._resample(audio, sample_rate, self.score_rate)

        segment_results = self._classify_segments(audio)

        music_segments = []
        for start, end, music_score, speech_score in segment_results:
            if music_score > music_threshold and music_score > speech_score:
                music_segments.append((start, end))

        # Merge adjacent segments
        if music_segments:
            merged = [music_segments[0]]
            for start, end in music_segments[1:]:
                if start <= merged[-1][1] + 0.1:  # 100ms tolerance
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            return merged

        return []


def classify_audio(
    audio: np.ndarray,
    sample_rate: int,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Convenience function to classify audio as music or speech.

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        device: Compute device

    Returns:
        Dictionary with classification results
    """
    classifier = ASTClassifier(device=device)
    return classifier(audio, sample_rate)
