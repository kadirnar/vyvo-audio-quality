"""Audio quality metrics for vyvo-audio-quality."""

from vyvo_audio_quality.metrics.nisqa import NISQA
from vyvo_audio_quality.metrics.dnsmos import DNSMOS
from vyvo_audio_quality.metrics.squim import SQUIM
from vyvo_audio_quality.metrics.vad import VAD
from vyvo_audio_quality.metrics.signal import SNR, SSNR, SISDR
from vyvo_audio_quality.metrics.srmr import SRMR
from vyvo_audio_quality.metrics.ast_classifier import ASTClassifier

__all__ = [
    # Non-intrusive (no reference needed)
    "NISQA",
    "DNSMOS",
    "SQUIM",
    "SRMR",
    "VAD",
    "ASTClassifier",
    # Signal metrics
    "SNR",
    "SSNR",
    "SISDR",
]

# Metric categories for easy access
NON_INTRUSIVE_METRICS = ["NISQA", "DNSMOS", "SQUIM", "SRMR", "VAD"]
INTRUSIVE_METRICS = ["SNR", "SSNR", "SISDR"]
GPU_METRICS = ["NISQA", "SQUIM", "ASTClassifier"]
CPU_METRICS = ["DNSMOS", "SRMR", "SNR", "SSNR", "SISDR", "VAD"]
