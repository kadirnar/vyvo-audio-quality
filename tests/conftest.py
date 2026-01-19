"""Pytest configuration and fixtures."""

import numpy as np
import pytest


@pytest.fixture
def sample_audio():
    """Generate a sample audio signal for testing."""
    duration = 3.0  # seconds
    sample_rate = 16000
    t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)

    # Generate a simple sine wave with some noise
    frequency = 440  # Hz
    audio = 0.5 * np.sin(2 * np.pi * frequency * t)
    audio += 0.1 * np.random.randn(len(audio))

    return audio.astype(np.float32), sample_rate


@pytest.fixture
def sample_rate():
    """Default sample rate for tests."""
    return 16000


@pytest.fixture
def device():
    """Get test device."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
