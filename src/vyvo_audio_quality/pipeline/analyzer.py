"""Quality Analyzer - Main analysis pipeline."""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from vyvo_audio_quality.audio.loader import AudioLoader, load_audio
from vyvo_audio_quality.core.device import get_device, get_device_info
from vyvo_audio_quality.pipeline.executor import MetricExecutor, MetricResult

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Complete analysis result for an audio file."""

    file_path: Optional[str]
    duration_seconds: float
    sample_rate: int
    metrics: Dict[str, Dict[str, Any]]
    summary: Dict[str, Any]
    success: bool
    errors: List[str]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


class QualityAnalyzer:
    """
    Main quality analysis pipeline.

    Combines multiple metrics to provide comprehensive audio quality assessment.
    Supports both non-intrusive (no reference) and intrusive (with reference) modes.

    Example:
        >>> analyzer = QualityAnalyzer(metrics=["NISQA", "DNSMOS", "VAD"])
        >>> result = analyzer.analyze("audio.wav")
        >>> print(result.summary)
    """

    # Default non-intrusive metrics
    DEFAULT_METRICS = ["NISQA", "DNSMOS", "SQUIM", "VAD"]

    def __init__(
        self,
        metrics: Optional[List[str]] = None,
        device: str = "auto",
        cpu_workers: int = 4,
    ):
        """
        Initialize the quality analyzer.

        Args:
            metrics: List of metric names to use (default: NISQA, DNSMOS, SQUIM, VAD)
            device: Device preference ("auto", "cuda", "cpu")
            cpu_workers: Number of threads for CPU metrics
        """
        self.metrics = metrics or self.DEFAULT_METRICS
        self.device = device
        self.cpu_workers = cpu_workers

        self._loader = AudioLoader(target_sr=16000)
        self._executor = MetricExecutor(cpu_workers=cpu_workers, device=device)
        self._metrics_loaded = False

    def _load_metrics(self) -> None:
        """Lazy load metric instances."""
        if self._metrics_loaded:
            return

        from vyvo_audio_quality.metrics import (
            NISQA,
            DNSMOS,
            SQUIM,
            VAD,
            SRMR,
            SNR,
            SSNR,
            SISDR,
            ASTClassifier,
        )

        metric_classes = {
            "NISQA": NISQA,
            "DNSMOS": DNSMOS,
            "SQUIM": SQUIM,
            "VAD": VAD,
            "SRMR": SRMR,
            "SNR": SNR,
            "SSNR": SSNR,
            "SISDR": SISDR,
            "ASTClassifier": ASTClassifier,
        }

        for metric_name in self.metrics:
            if metric_name in metric_classes:
                metric_class = metric_classes[metric_name]
                # Pass device for GPU metrics
                if metric_name in ["NISQA", "SQUIM", "VAD", "ASTClassifier"]:
                    metric = metric_class(device=self.device)
                else:
                    metric = metric_class()
                self._executor.register_metric(metric_name, metric)
            else:
                logger.warning(f"Unknown metric: {metric_name}")

        self._metrics_loaded = True

    def analyze(
        self,
        audio_input: Union[str, Path, np.ndarray, dict],
        sample_rate: Optional[int] = None,
        reference: Optional[Union[str, Path, np.ndarray]] = None,
    ) -> AnalysisResult:
        """
        Analyze audio quality.

        Args:
            audio_input: Audio file path, numpy array, or HuggingFace dict
            sample_rate: Sample rate (required for array input)
            reference: Reference audio (for intrusive metrics)

        Returns:
            AnalysisResult with all metric scores
        """
        self._load_metrics()

        errors = []
        file_path = None

        # Load audio
        try:
            if isinstance(audio_input, (str, Path)):
                file_path = str(audio_input)

            audio, sr = self._loader.load(audio_input, sample_rate)
            duration = len(audio) / sr

        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            return AnalysisResult(
                file_path=file_path,
                duration_seconds=0,
                sample_rate=0,
                metrics={},
                summary={},
                success=False,
                errors=[f"Failed to load audio: {e}"],
            )

        # Load reference if provided
        ref_audio = None
        if reference is not None:
            try:
                ref_audio, ref_sr = self._loader.load(reference, sample_rate)
            except Exception as e:
                errors.append(f"Failed to load reference: {e}")

        # Execute metrics
        results = self._executor.execute(
            audio=audio,
            sample_rate=sr,
            metrics=self.metrics,
            reference=ref_audio,
        )

        # Collect scores
        metric_scores = {}
        for metric_name, result in results.items():
            if result.success:
                metric_scores[metric_name] = result.scores
            else:
                errors.append(f"{metric_name}: {result.error}")
                metric_scores[metric_name] = {"error": result.error}

        # Generate summary
        summary = self._generate_summary(metric_scores, duration)

        return AnalysisResult(
            file_path=file_path,
            duration_seconds=duration,
            sample_rate=sr,
            metrics=metric_scores,
            summary=summary,
            success=len(errors) == 0,
            errors=errors,
        )

    def analyze_batch(
        self,
        audio_inputs: List[Union[str, Path, np.ndarray]],
        sample_rate: Optional[int] = None,
    ) -> List[AnalysisResult]:
        """
        Analyze a batch of audio files.

        Args:
            audio_inputs: List of audio inputs
            sample_rate: Sample rate (for array inputs)

        Returns:
            List of AnalysisResult objects
        """
        results = []
        for audio_input in audio_inputs:
            result = self.analyze(audio_input, sample_rate)
            results.append(result)
        return results

    def _generate_summary(
        self,
        metric_scores: Dict[str, Dict[str, Any]],
        duration: float,
    ) -> Dict[str, Any]:
        """Generate a summary from metric scores."""
        summary = {
            "overall_quality": None,
            "speech_quality": None,
            "noise_level": None,
            "speech_ratio": None,
        }

        # Extract key scores
        if "NISQA" in metric_scores and "mos_pred" in metric_scores["NISQA"]:
            summary["overall_quality"] = metric_scores["NISQA"]["mos_pred"]

        if "DNSMOS" in metric_scores:
            dnsmos = metric_scores["DNSMOS"]
            if "OVRL" in dnsmos:
                if summary["overall_quality"] is None:
                    summary["overall_quality"] = dnsmos["OVRL"]
                summary["speech_quality"] = dnsmos.get("SIG")
                summary["noise_level"] = dnsmos.get("BAK")

        if "SQUIM" in metric_scores:
            squim = metric_scores["SQUIM"]
            if "pesq" in squim and summary["overall_quality"] is None:
                summary["overall_quality"] = squim["pesq"]

        if "VAD" in metric_scores:
            vad = metric_scores["VAD"]
            summary["speech_ratio"] = vad.get("speech_ratio")

        # Quality grade
        if summary["overall_quality"] is not None:
            mos = summary["overall_quality"]
            if mos >= 4.0:
                summary["quality_grade"] = "Excellent"
            elif mos >= 3.5:
                summary["quality_grade"] = "Good"
            elif mos >= 3.0:
                summary["quality_grade"] = "Fair"
            elif mos >= 2.5:
                summary["quality_grade"] = "Poor"
            else:
                summary["quality_grade"] = "Bad"

        return summary

    def get_device_info(self) -> Dict[str, Any]:
        """Get information about the compute device."""
        return get_device_info()


def analyze_audio(
    audio_input: Union[str, Path, np.ndarray],
    metrics: Optional[List[str]] = None,
    device: str = "auto",
) -> AnalysisResult:
    """
    Convenience function to analyze audio quality.

    Args:
        audio_input: Audio file path or numpy array
        metrics: List of metrics to use
        device: Compute device

    Returns:
        AnalysisResult with all metric scores
    """
    analyzer = QualityAnalyzer(metrics=metrics, device=device)
    return analyzer.analyze(audio_input)
