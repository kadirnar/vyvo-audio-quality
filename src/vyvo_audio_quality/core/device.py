"""Device selection for audio quality analysis."""

import torch


def get_device(preference: str = "auto") -> torch.device:
    """
    Get the best available compute device.

    Args:
        preference: "auto", "cuda", "mps", or "cpu"

    Returns:
        torch.device for computation

    Priority: CUDA -> CPU (MPS disabled due to compatibility issues with audio models)

    Note: MPS is disabled by default because many audio models (Silero VAD,
    torchaudio pipelines, torchmetrics NISQA) have compatibility issues with MPS.
    Use 'mps' preference explicitly if you want to try it.
    """
    if preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif preference == "mps" and torch.backends.mps.is_available():
        # MPS explicitly requested - user accepts compatibility risks
        return torch.device("mps")
    elif preference == "cpu":
        return torch.device("cpu")
    elif preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Skip MPS in auto mode due to compatibility issues
        return torch.device("cpu")
    else:
        return torch.device("cpu")


def get_device_info() -> dict:
    """Get information about available devices."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "selected": str(get_device()),
    }

    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 2
        )

    return info
