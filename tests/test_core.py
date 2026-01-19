"""Tests for core module."""

import pytest
import torch

from vyvo_audio_quality.core.device import get_device, get_device_info


class TestDevice:
    """Tests for device management."""

    def test_get_device_auto(self):
        """Test auto device selection."""
        device = get_device("auto")
        assert isinstance(device, torch.device)

    def test_get_device_cpu(self):
        """Test CPU device selection."""
        device = get_device("cpu")
        assert device.type == "cpu"

    def test_get_device_invalid(self):
        """Test invalid device falls back to CPU."""
        device = get_device("invalid")
        assert device.type == "cpu"

    def test_get_device_info(self):
        """Test device info retrieval."""
        info = get_device_info()

        assert "cuda_available" in info
        assert "mps_available" in info
        assert "selected" in info

        assert isinstance(info["cuda_available"], bool)
        assert isinstance(info["mps_available"], bool)
