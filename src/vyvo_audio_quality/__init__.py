"""
vyvo-audio-quality: Professional audio quality analysis library.

A comprehensive toolkit for speech and audio quality assessment,
featuring multiple metrics, parallel processing, and GPU acceleration.

Main features:
    - Multiple quality metrics (NISQA, DNSMOS, SQUIM, VAD, etc.)
    - Parallel processing for CPU metrics
    - Dataset filtering and cleaning
    - Smart audio segmentation
    - HuggingFace datasets integration
"""

from vyvo_audio_quality.utils.device import get_device, get_device_info
from vyvo_audio_quality.pipeline.analyzer import QualityAnalyzer
from vyvo_audio_quality.datasets.filter import DatasetFilter, FilterConfig
from vyvo_audio_quality.datasets.cleaner import DatasetCleaner, CleaningConfig

__version__ = "0.1.0"
__all__ = [
    # Core
    "get_device",
    "get_device_info",
    # Pipeline
    "QualityAnalyzer",
    # Datasets
    "DatasetFilter",
    "FilterConfig",
    "DatasetCleaner",
    "CleaningConfig",
    # Version
    "__version__",
]
