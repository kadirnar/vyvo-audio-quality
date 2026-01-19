"""Tests for metrics module."""

import numpy as np
import pytest

from vyvo_audio_quality.metrics.signal import SNR, SSNR, SISDR


class TestSignalMetrics:
    """Tests for signal-based metrics."""

    def test_snr_identical_signals(self, sample_audio):
        """Test SNR with identical signals returns high value."""
        audio, sr = sample_audio
        metric = SNR()

        result = metric(audio, sr, reference=audio)

        assert "snr_db" in result
        # Identical signals should have very high SNR
        assert result["snr_db"] > 30

    def test_snr_requires_reference(self, sample_audio):
        """Test SNR raises error without reference."""
        audio, sr = sample_audio
        metric = SNR()

        with pytest.raises(ValueError, match="requires reference"):
            metric(audio, sr)

    def test_ssnr_computation(self, sample_audio):
        """Test SSNR computation."""
        audio, sr = sample_audio
        # Add some noise
        noisy = audio + 0.2 * np.random.randn(len(audio)).astype(np.float32)

        metric = SSNR()
        result = metric(noisy, sr, reference=audio)

        assert "ssnr_db" in result
        assert "num_frames" in result
        assert result["num_frames"] > 0

    def test_sisdr_computation(self, sample_audio):
        """Test SI-SDR computation."""
        audio, sr = sample_audio

        metric = SISDR()
        result = metric(audio, sr, reference=audio)

        assert "si_sdr_db" in result
        # Identical signals should have very high SI-SDR
        assert result["si_sdr_db"] > 30


class TestMetricBase:
    """Tests for MetricBase functionality."""

    def test_metric_is_callable(self, sample_audio):
        """Test that metrics are callable."""
        audio, sr = sample_audio
        metric = SNR()

        # Should be callable without explicit compute()
        result = metric(audio, sr, reference=audio)
        assert isinstance(result, dict)

    def test_metric_repr(self):
        """Test metric string representation."""
        metric = SNR()
        repr_str = repr(metric)

        assert "SNR" in repr_str
        assert "intrusive=True" in repr_str
