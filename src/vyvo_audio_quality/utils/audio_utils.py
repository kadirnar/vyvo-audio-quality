"""Audio utility functions."""

import numpy as np
import torch
import torchaudio


def resample_audio(
    audio: np.ndarray, orig_sr: int, target_sr: int
) -> np.ndarray:
    """
    Resample audio to target sample rate using torchaudio.

    Args:
        audio: Input audio array (mono or stereo)
        orig_sr: Original sample rate
        target_sr: Target sample rate

    Returns:
        Resampled audio array
    """
    if orig_sr == target_sr:
        return audio

    audio_tensor = torch.from_numpy(audio).float()
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)

    resampled = torchaudio.functional.resample(audio_tensor, orig_sr, target_sr)
    return resampled.squeeze(0).numpy()
