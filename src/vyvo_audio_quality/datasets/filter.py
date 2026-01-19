"""Dataset filtering based on audio quality metrics."""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from tqdm import tqdm

from vyvo_audio_quality.audio.loader import load_audio
from vyvo_audio_quality.pipeline.executor import MetricExecutor

logger = logging.getLogger(__name__)


@dataclass
class FilterConfig:
    """Configuration for dataset filtering.

    Attributes:
        min_mos: Minimum MOS score (NISQA/DNSMOS) - default 2.5
        max_mos: Maximum MOS score - default None (no limit)
        min_speech_ratio: Minimum speech ratio from VAD - default 0.5
        max_music_score: Maximum music score from AST - default 0.5
        min_duration: Minimum audio duration in seconds - default 1.0
        max_duration: Maximum audio duration in seconds - default 30.0
        min_snr: Minimum SNR in dB (if reference available) - default None
        custom_filters: List of custom filter functions
    """

    min_mos: float = 2.5
    max_mos: Optional[float] = None
    min_speech_ratio: float = 0.5
    max_music_score: float = 0.5
    min_duration: float = 1.0
    max_duration: float = 30.0
    min_snr: Optional[float] = None
    custom_filters: List[Callable[[Dict[str, Any]], bool]] = field(
        default_factory=list
    )


@dataclass
class FilterResult:
    """Result of filtering a single sample."""

    passed: bool
    reason: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


class DatasetFilter:
    """
    Filter datasets based on audio quality metrics.

    Supports HuggingFace datasets and custom iterables.

    Example:
        >>> from vyvo_audio_quality.datasets import DatasetFilter, FilterConfig
        >>>
        >>> config = FilterConfig(min_mos=3.0, min_speech_ratio=0.8)
        >>> filter = DatasetFilter(config, metrics=["NISQA", "DNSMOS", "VAD"])
        >>>
        >>> # Filter HuggingFace dataset
        >>> filtered = filter.filter_dataset(
        ...     source="username/raw-dataset",
        ...     target="username/clean-dataset",
        ...     push_to_hub=True,
        ... )
    """

    def __init__(
        self,
        config: Optional[FilterConfig] = None,
        metrics: Optional[List[str]] = None,
        device: str = "auto",
        cpu_workers: int = 4,
    ):
        """
        Initialize the dataset filter.

        Args:
            config: Filter configuration (default: FilterConfig())
            metrics: List of metrics to compute (default: NISQA, DNSMOS, VAD)
            device: Compute device for GPU metrics
            cpu_workers: Number of workers for CPU metrics
        """
        self.config = config or FilterConfig()
        self.metrics = metrics or ["NISQA", "DNSMOS", "VAD"]
        self.device = device
        self.cpu_workers = cpu_workers

        self._executor: Optional[MetricExecutor] = None
        self._stats = {
            "total": 0,
            "passed": 0,
            "failed_mos": 0,
            "failed_speech_ratio": 0,
            "failed_music": 0,
            "failed_duration": 0,
            "failed_custom": 0,
            "failed_error": 0,
        }

    def _init_executor(self) -> None:
        """Initialize the metric executor."""
        if self._executor is not None:
            return

        from vyvo_audio_quality.metrics import (
            NISQA,
            DNSMOS,
            SQUIM,
            VAD,
            SRMR,
            ASTClassifier,
        )

        metric_classes = {
            "NISQA": NISQA,
            "DNSMOS": DNSMOS,
            "SQUIM": SQUIM,
            "VAD": VAD,
            "SRMR": SRMR,
            "ASTClassifier": ASTClassifier,
        }

        self._executor = MetricExecutor(
            cpu_workers=self.cpu_workers, device=self.device
        )

        for metric_name in self.metrics:
            if metric_name in metric_classes:
                metric_class = metric_classes[metric_name]
                if metric_name in ["NISQA", "SQUIM", "VAD", "ASTClassifier"]:
                    metric = metric_class(device=self.device)
                else:
                    metric = metric_class()
                self._executor.register_metric(metric_name, metric)

    def filter_sample(
        self,
        audio: np.ndarray,
        sample_rate: int,
        compute_metrics: bool = True,
    ) -> FilterResult:
        """
        Filter a single audio sample.

        Args:
            audio: Audio array
            sample_rate: Sample rate
            compute_metrics: Whether to compute metrics (False to skip)

        Returns:
            FilterResult with pass/fail status and metrics
        """
        self._init_executor()
        self._stats["total"] += 1

        # Check duration
        duration = len(audio) / sample_rate
        if duration < self.config.min_duration:
            self._stats["failed_duration"] += 1
            return FilterResult(
                passed=False,
                reason=f"duration_too_short ({duration:.1f}s < {self.config.min_duration}s)",
            )

        if duration > self.config.max_duration:
            self._stats["failed_duration"] += 1
            return FilterResult(
                passed=False,
                reason=f"duration_too_long ({duration:.1f}s > {self.config.max_duration}s)",
            )

        if not compute_metrics:
            self._stats["passed"] += 1
            return FilterResult(passed=True, metrics={"duration": duration})

        # Compute metrics
        try:
            results = self._executor.execute(audio, sample_rate, self.metrics)
        except Exception as e:
            self._stats["failed_error"] += 1
            return FilterResult(passed=False, reason=f"metric_error: {e}")

        # Extract scores
        metrics = {"duration": duration}
        mos_score = None
        speech_ratio = None
        music_score = None

        for metric_name, result in results.items():
            if not result.success:
                continue

            metrics[metric_name] = result.scores

            # Extract MOS
            if metric_name == "NISQA" and "mos_pred" in result.scores:
                mos_score = result.scores["mos_pred"]
            elif metric_name == "DNSMOS" and "OVRL" in result.scores:
                if mos_score is None:
                    mos_score = result.scores["OVRL"]
            elif metric_name == "SQUIM" and "pesq" in result.scores:
                if mos_score is None:
                    mos_score = result.scores["pesq"]

            # Extract speech ratio
            if metric_name == "VAD" and "speech_ratio" in result.scores:
                speech_ratio = result.scores["speech_ratio"]

            # Extract music score
            if metric_name == "ASTClassifier" and "music_score" in result.scores:
                music_score = result.scores["music_score"]

        # Apply filters
        if mos_score is not None:
            if mos_score < self.config.min_mos:
                self._stats["failed_mos"] += 1
                return FilterResult(
                    passed=False,
                    reason=f"mos_too_low ({mos_score:.2f} < {self.config.min_mos})",
                    metrics=metrics,
                )
            if self.config.max_mos and mos_score > self.config.max_mos:
                self._stats["failed_mos"] += 1
                return FilterResult(
                    passed=False,
                    reason=f"mos_too_high ({mos_score:.2f} > {self.config.max_mos})",
                    metrics=metrics,
                )

        if speech_ratio is not None:
            if speech_ratio < self.config.min_speech_ratio:
                self._stats["failed_speech_ratio"] += 1
                return FilterResult(
                    passed=False,
                    reason=f"speech_ratio_too_low ({speech_ratio:.2f} < {self.config.min_speech_ratio})",
                    metrics=metrics,
                )

        if music_score is not None:
            if music_score > self.config.max_music_score:
                self._stats["failed_music"] += 1
                return FilterResult(
                    passed=False,
                    reason=f"music_score_too_high ({music_score:.2f} > {self.config.max_music_score})",
                    metrics=metrics,
                )

        # Apply custom filters
        for custom_filter in self.config.custom_filters:
            try:
                if not custom_filter(metrics):
                    self._stats["failed_custom"] += 1
                    return FilterResult(
                        passed=False,
                        reason="failed_custom_filter",
                        metrics=metrics,
                    )
            except Exception as e:
                logger.warning(f"Custom filter error: {e}")

        self._stats["passed"] += 1
        return FilterResult(passed=True, metrics=metrics)

    def filter_dataset(
        self,
        source: Union[str, Any],
        target: Optional[str] = None,
        split: str = "train",
        audio_column: str = "audio",
        text_column: str = "text",
        max_samples: Optional[int] = None,
        push_to_hub: bool = False,
        save_local: Optional[str] = None,
        add_metrics: bool = True,
    ) -> Any:
        """
        Filter a HuggingFace dataset.

        Args:
            source: Source dataset name or Dataset object
            target: Target dataset name for Hub (optional)
            split: Dataset split to process
            audio_column: Name of audio column
            text_column: Name of text column
            max_samples: Maximum samples to process (None = all)
            push_to_hub: Push filtered dataset to HuggingFace Hub
            save_local: Save filtered dataset locally to this path
            add_metrics: Add computed metrics as columns

        Returns:
            Filtered Dataset object
        """
        try:
            from datasets import Dataset, load_dataset, Audio
        except ImportError:
            raise ImportError(
                "datasets library required. Install with: pip install datasets"
            )

        self._init_executor()

        # Reset stats
        self._stats = {k: 0 for k in self._stats}

        # Load dataset
        if isinstance(source, str):
            logger.info(f"Loading dataset: {source}")
            dataset = load_dataset(source, split=split)
        else:
            dataset = source

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        logger.info(f"Processing {len(dataset)} samples...")

        # Process samples
        filtered_samples = []

        for idx, sample in enumerate(tqdm(dataset, desc="Filtering")):
            audio_data = sample.get(audio_column)
            if audio_data is None:
                continue

            try:
                # Load audio
                if isinstance(audio_data, dict):
                    audio = np.array(audio_data["array"], dtype=np.float32)
                    sr = audio_data.get("sampling_rate", 16000)
                else:
                    audio, sr = load_audio(audio_data, target_sr=16000)

                # Filter
                result = self.filter_sample(audio, sr)

                if result.passed:
                    new_sample = {
                        audio_column: {
                            "array": audio,
                            "sampling_rate": sr,
                        },
                        text_column: sample.get(text_column, ""),
                    }

                    # Add metrics if requested
                    if add_metrics and result.metrics:
                        for metric_name, scores in result.metrics.items():
                            if isinstance(scores, dict):
                                for key, value in scores.items():
                                    if isinstance(value, (int, float)):
                                        new_sample[f"{metric_name}_{key}"] = value
                            elif isinstance(scores, (int, float)):
                                new_sample[metric_name] = scores

                    filtered_samples.append(new_sample)

            except Exception as e:
                logger.warning(f"Sample {idx} error: {e}")
                self._stats["failed_error"] += 1
                continue

        # Create filtered dataset
        if not filtered_samples:
            logger.warning("No samples passed filtering!")
            return Dataset.from_list([])

        filtered_dataset = Dataset.from_list(filtered_samples)
        filtered_dataset = filtered_dataset.cast_column(
            audio_column, Audio(sampling_rate=16000)
        )

        # Log stats
        self._log_stats()

        # Save/push
        if save_local:
            logger.info(f"Saving to: {save_local}")
            filtered_dataset.save_to_disk(save_local)

        if push_to_hub and target:
            logger.info(f"Pushing to: {target}")
            filtered_dataset.push_to_hub(target, split=split)

        return filtered_dataset

    def _log_stats(self) -> None:
        """Log filtering statistics."""
        total = self._stats["total"]
        passed = self._stats["passed"]

        logger.info("=" * 50)
        logger.info("FILTERING COMPLETE")
        logger.info("=" * 50)
        logger.info(f"Total processed: {total}")
        logger.info(
            f"Passed: {passed} ({passed/total*100:.1f}%)" if total > 0 else "Passed: 0"
        )
        logger.info("-" * 30)
        logger.info("Failure breakdown:")
        logger.info(f"  - MOS too low/high: {self._stats['failed_mos']}")
        logger.info(f"  - Speech ratio too low: {self._stats['failed_speech_ratio']}")
        logger.info(f"  - Music score too high: {self._stats['failed_music']}")
        logger.info(f"  - Duration out of range: {self._stats['failed_duration']}")
        logger.info(f"  - Custom filter: {self._stats['failed_custom']}")
        logger.info(f"  - Errors: {self._stats['failed_error']}")
        logger.info("=" * 50)

    def get_stats(self) -> Dict[str, int]:
        """Get filtering statistics."""
        return self._stats.copy()

    def reset_stats(self) -> None:
        """Reset filtering statistics."""
        self._stats = {k: 0 for k in self._stats}
