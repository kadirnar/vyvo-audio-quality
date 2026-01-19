"""Dataset cleaning and preprocessing utilities."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np
from tqdm import tqdm

from vyvo_audio_quality.audio.loader import load_audio
from vyvo_audio_quality.audio.processor import AudioProcessor

logger = logging.getLogger(__name__)


@dataclass
class CleaningConfig:
    """Configuration for dataset cleaning.

    Attributes:
        target_sr: Target sample rate
        normalize: Whether to normalize audio
        target_db: Target loudness for normalization
        trim_silence: Whether to trim silence
        trim_threshold_db: Threshold for silence trimming
        remove_music: Whether to remove music segments
        music_threshold: Threshold for music detection
        min_speech_ratio: Minimum speech ratio after cleaning
    """

    target_sr: int = 16000
    normalize: bool = True
    target_db: float = -20.0
    trim_silence: bool = True
    trim_threshold_db: float = -40.0
    remove_music: bool = False
    music_threshold: float = 0.7
    min_speech_ratio: float = 0.3


class DatasetCleaner:
    """
    Clean and preprocess audio datasets.

    Performs operations like:
    - Resampling to target sample rate
    - Normalization
    - Silence trimming
    - Music segment removal
    - Quality-based filtering

    Example:
        >>> from vyvo_audio_quality.datasets import DatasetCleaner, CleaningConfig
        >>>
        >>> config = CleaningConfig(normalize=True, trim_silence=True)
        >>> cleaner = DatasetCleaner(config)
        >>>
        >>> # Clean a dataset
        >>> cleaned = cleaner.clean_dataset(
        ...     source="username/raw-dataset",
        ...     target="username/clean-dataset",
        ... )
    """

    def __init__(
        self,
        config: Optional[CleaningConfig] = None,
        device: str = "auto",
    ):
        """
        Initialize the dataset cleaner.

        Args:
            config: Cleaning configuration
            device: Compute device for GPU operations
        """
        self.config = config or CleaningConfig()
        self.device = device
        self._processor = AudioProcessor(target_sr=self.config.target_sr)
        self._vad = None
        self._ast = None

    def _init_models(self) -> None:
        """Initialize models for cleaning."""
        if self.config.trim_silence and self._vad is None:
            from vyvo_audio_quality.metrics import VAD

            self._vad = VAD(device=self.device)

        if self.config.remove_music and self._ast is None:
            from vyvo_audio_quality.metrics import ASTClassifier

            self._ast = ASTClassifier(device=self.device)

    def clean_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Clean a single audio sample.

        Args:
            audio: Audio array
            sample_rate: Sample rate

        Returns:
            Tuple of (cleaned_audio, metadata)
            cleaned_audio is None if sample should be discarded
        """
        self._init_models()

        metadata = {
            "original_duration": len(audio) / sample_rate,
            "original_sr": sample_rate,
        }

        # Resample if needed
        if sample_rate != self.config.target_sr:
            audio = self._processor.resample(audio, sample_rate, self.config.target_sr)
            sample_rate = self.config.target_sr

        # Convert to mono
        audio = self._processor.to_mono(audio)

        # Trim silence
        if self.config.trim_silence:
            audio, start, end = self._processor.trim_silence(
                audio,
                sample_rate,
                threshold_db=self.config.trim_threshold_db,
            )
            metadata["trimmed_start"] = start / sample_rate
            metadata["trimmed_end"] = end / sample_rate

        # Check if audio is too short after trimming
        if len(audio) < sample_rate * 0.5:  # Less than 0.5 seconds
            return None, {"reason": "too_short_after_trim", **metadata}

        # Remove music segments
        if self.config.remove_music and self._ast is not None:
            audio, music_metadata = self._remove_music(audio, sample_rate)
            metadata.update(music_metadata)

            if audio is None:
                return None, {"reason": "all_music", **metadata}

        # Check speech ratio
        if self._vad is not None:
            vad_result = self._vad(audio, sample_rate)
            speech_ratio = vad_result.get("speech_ratio", 1.0)
            metadata["speech_ratio"] = speech_ratio

            if speech_ratio < self.config.min_speech_ratio:
                return None, {"reason": "low_speech_ratio", **metadata}

        # Normalize
        if self.config.normalize:
            audio = self._processor.normalize(audio, target_db=self.config.target_db)

        metadata["final_duration"] = len(audio) / sample_rate
        metadata["final_sr"] = sample_rate

        return audio, metadata

    def _remove_music(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Remove music segments from audio."""
        if self._ast is None:
            return audio, {}

        # Get music segments
        music_segments = self._ast.get_music_segments(
            audio, sample_rate, music_threshold=self.config.music_threshold
        )

        if not music_segments:
            return audio, {"music_removed": 0.0}

        # Create mask to keep non-music parts
        keep_mask = np.ones(len(audio), dtype=bool)

        total_removed = 0.0
        for start, end in music_segments:
            start_sample = int(start * sample_rate)
            end_sample = int(end * sample_rate)
            keep_mask[start_sample:end_sample] = False
            total_removed += end - start

        filtered_audio = audio[keep_mask]

        if len(filtered_audio) < sample_rate * 0.5:
            return None, {"music_removed": total_removed, "status": "all_music"}

        return filtered_audio, {"music_removed": total_removed}

    def clean_dataset(
        self,
        source: Union[str, Any],
        target: Optional[str] = None,
        split: str = "train",
        audio_column: str = "audio",
        text_column: str = "text",
        max_samples: Optional[int] = None,
        push_to_hub: bool = False,
        save_local: Optional[str] = None,
    ) -> Any:
        """
        Clean a HuggingFace dataset.

        Args:
            source: Source dataset name or Dataset object
            target: Target dataset name for Hub
            split: Dataset split to process
            audio_column: Name of audio column
            text_column: Name of text column
            max_samples: Maximum samples to process
            push_to_hub: Push to HuggingFace Hub
            save_local: Save locally to this path

        Returns:
            Cleaned Dataset object
        """
        try:
            from datasets import Dataset, load_dataset, Audio
        except ImportError:
            raise ImportError(
                "datasets library required. Install with: pip install datasets"
            )

        self._init_models()

        # Load dataset
        if isinstance(source, str):
            logger.info(f"Loading dataset: {source}")
            dataset = load_dataset(source, split=split)
        else:
            dataset = source

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        logger.info(f"Cleaning {len(dataset)} samples...")

        # Process samples
        cleaned_samples = []
        stats = {"total": 0, "passed": 0, "failed": 0}

        for idx, sample in enumerate(tqdm(dataset, desc="Cleaning")):
            stats["total"] += 1

            audio_data = sample.get(audio_column)
            if audio_data is None:
                stats["failed"] += 1
                continue

            try:
                # Load audio
                if isinstance(audio_data, dict):
                    audio = np.array(audio_data["array"], dtype=np.float32)
                    sr = audio_data.get("sampling_rate", 16000)
                else:
                    audio, sr = load_audio(audio_data, target_sr=16000)

                # Clean
                cleaned_audio, metadata = self.clean_audio(audio, sr)

                if cleaned_audio is not None:
                    cleaned_samples.append(
                        {
                            audio_column: {
                                "array": cleaned_audio,
                                "sampling_rate": self.config.target_sr,
                            },
                            text_column: sample.get(text_column, ""),
                        }
                    )
                    stats["passed"] += 1
                else:
                    stats["failed"] += 1
                    logger.debug(f"Sample {idx} discarded: {metadata.get('reason')}")

            except Exception as e:
                logger.warning(f"Sample {idx} error: {e}")
                stats["failed"] += 1

        # Log stats
        logger.info("=" * 50)
        logger.info("CLEANING COMPLETE")
        logger.info("=" * 50)
        logger.info(f"Total: {stats['total']}")
        logger.info(
            f"Passed: {stats['passed']} ({stats['passed']/stats['total']*100:.1f}%)"
            if stats["total"] > 0
            else "Passed: 0"
        )
        logger.info(f"Failed: {stats['failed']}")
        logger.info("=" * 50)

        # Create dataset
        if not cleaned_samples:
            logger.warning("No samples after cleaning!")
            return Dataset.from_list([])

        cleaned_dataset = Dataset.from_list(cleaned_samples)
        cleaned_dataset = cleaned_dataset.cast_column(
            audio_column, Audio(sampling_rate=self.config.target_sr)
        )

        # Save/push
        if save_local:
            logger.info(f"Saving to: {save_local}")
            cleaned_dataset.save_to_disk(save_local)

        if push_to_hub and target:
            logger.info(f"Pushing to: {target}")
            cleaned_dataset.push_to_hub(target, split=split)

        return cleaned_dataset
