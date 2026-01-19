"""Parallel execution of audio quality metrics."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np

from vyvo_audio_quality.core.base import MetricBase
from vyvo_audio_quality.core.device import get_device

logger = logging.getLogger(__name__)

# Default number of worker threads for CPU metrics
DEFAULT_CPU_WORKERS = int(os.environ.get("QUALITY_CPU_WORKERS", "4"))


@dataclass
class MetricResult:
    """Result from a metric computation."""

    metric_name: str
    scores: Dict[str, Any]
    success: bool
    error: Optional[str] = None
    duration_ms: float = 0.0


class MetricExecutor:
    """
    Parallel executor for audio quality metrics.

    Uses ThreadPoolExecutor for CPU-bound metrics (DNSMOS, SRMR, signal metrics)
    and sequential execution for GPU metrics (NISQA, SQUIM, AST) to avoid
    GPU memory conflicts.

    Attributes:
        cpu_workers: Number of threads for CPU metrics
        gpu_metrics: List of metric names that use GPU
    """

    # Metrics that should run on GPU (sequential)
    GPU_METRICS = {"NISQA", "SQUIM", "ASTClassifier", "VAD"}

    # Metrics that run on CPU (parallel)
    CPU_METRICS = {"DNSMOS", "SRMR", "SNR", "SSNR", "SISDR"}

    def __init__(
        self,
        cpu_workers: int = DEFAULT_CPU_WORKERS,
        device: str = "auto",
    ):
        """
        Initialize the metric executor.

        Args:
            cpu_workers: Number of worker threads for CPU metrics
            device: Device preference for GPU metrics
        """
        self.cpu_workers = cpu_workers
        self.device = device
        self._metrics: Dict[str, MetricBase] = {}

    def register_metric(
        self,
        name: str,
        metric: Union[MetricBase, Type[MetricBase]],
    ) -> None:
        """
        Register a metric for execution.

        Args:
            name: Metric name
            metric: Metric instance or class
        """
        if isinstance(metric, type):
            metric = metric()
        self._metrics[name] = metric

    def register_metrics(
        self,
        metrics: Dict[str, Union[MetricBase, Type[MetricBase]]],
    ) -> None:
        """Register multiple metrics at once."""
        for name, metric in metrics.items():
            self.register_metric(name, metric)

    def execute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        metrics: Optional[List[str]] = None,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, MetricResult]:
        """
        Execute metrics on audio.

        Runs CPU metrics in parallel using ThreadPoolExecutor,
        and GPU metrics sequentially to avoid memory conflicts.

        Args:
            audio: Audio signal
            sample_rate: Sample rate
            metrics: List of metric names to run (None = all registered)
            reference: Reference audio for intrusive metrics

        Returns:
            Dictionary mapping metric names to MetricResult objects
        """
        import time

        if metrics is None:
            metrics = list(self._metrics.keys())

        results = {}

        # Separate CPU and GPU metrics
        cpu_metrics = [m for m in metrics if m in self.CPU_METRICS and m in self._metrics]
        gpu_metrics = [m for m in metrics if m in self.GPU_METRICS and m in self._metrics]
        other_metrics = [
            m for m in metrics
            if m not in self.CPU_METRICS
            and m not in self.GPU_METRICS
            and m in self._metrics
        ]

        # Execute GPU metrics sequentially
        for metric_name in gpu_metrics + other_metrics:
            start = time.time()
            try:
                metric = self._metrics[metric_name]
                scores = metric(audio, sample_rate, reference)
                results[metric_name] = MetricResult(
                    metric_name=metric_name,
                    scores=scores,
                    success=True,
                    duration_ms=(time.time() - start) * 1000,
                )
            except Exception as e:
                logger.warning(f"Metric {metric_name} failed: {e}")
                results[metric_name] = MetricResult(
                    metric_name=metric_name,
                    scores={},
                    success=False,
                    error=str(e),
                    duration_ms=(time.time() - start) * 1000,
                )

        # Execute CPU metrics in parallel
        if cpu_metrics:
            with ThreadPoolExecutor(max_workers=self.cpu_workers) as executor:
                future_to_metric = {
                    executor.submit(
                        self._execute_single,
                        metric_name,
                        audio,
                        sample_rate,
                        reference,
                    ): metric_name
                    for metric_name in cpu_metrics
                }

                for future in as_completed(future_to_metric):
                    metric_name = future_to_metric[future]
                    try:
                        result = future.result()
                        results[metric_name] = result
                    except Exception as e:
                        logger.warning(f"Metric {metric_name} failed: {e}")
                        results[metric_name] = MetricResult(
                            metric_name=metric_name,
                            scores={},
                            success=False,
                            error=str(e),
                        )

        return results

    def _execute_single(
        self,
        metric_name: str,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray],
    ) -> MetricResult:
        """Execute a single metric."""
        import time

        start = time.time()
        try:
            metric = self._metrics[metric_name]
            scores = metric(audio, sample_rate, reference)
            return MetricResult(
                metric_name=metric_name,
                scores=scores,
                success=True,
                duration_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            return MetricResult(
                metric_name=metric_name,
                scores={},
                success=False,
                error=str(e),
                duration_ms=(time.time() - start) * 1000,
            )

    def execute_batch(
        self,
        audio_list: List[np.ndarray],
        sample_rates: Union[int, List[int]],
        metrics: Optional[List[str]] = None,
        references: Optional[List[np.ndarray]] = None,
    ) -> List[Dict[str, MetricResult]]:
        """
        Execute metrics on a batch of audio files.

        Args:
            audio_list: List of audio signals
            sample_rates: Single sample rate or list of sample rates
            metrics: List of metric names to run
            references: List of reference audio (or None)

        Returns:
            List of result dictionaries, one per audio
        """
        if isinstance(sample_rates, int):
            sample_rates = [sample_rates] * len(audio_list)

        if references is None:
            references = [None] * len(audio_list)

        results = []
        for audio, sr, ref in zip(audio_list, sample_rates, references):
            result = self.execute(audio, sr, metrics, ref)
            results.append(result)

        return results


def execute_metrics_parallel(
    audio: np.ndarray,
    sample_rate: int,
    metrics: List[Union[MetricBase, Type[MetricBase]]],
    reference: Optional[np.ndarray] = None,
    cpu_workers: int = DEFAULT_CPU_WORKERS,
) -> Dict[str, MetricResult]:
    """
    Convenience function to execute multiple metrics in parallel.

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        metrics: List of metric instances or classes
        reference: Reference audio for intrusive metrics
        cpu_workers: Number of CPU workers

    Returns:
        Dictionary of metric results
    """
    executor = MetricExecutor(cpu_workers=cpu_workers)

    for metric in metrics:
        if isinstance(metric, type):
            metric = metric()
        executor.register_metric(metric.name, metric)

    return executor.execute(audio, sample_rate, reference=reference)
