import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
from vyvodata.pipelines.speechscore_pipeline import SpeechScorePredictor


class AudioQualityMetric:
    """
    Unified audio quality metric wrapper.

    Supports:
    - NISQA: Non-intrusive speech quality assessment (vyvodata)
    - DNSMOS: Deep noise suppression MOS (vyvodata)
    - VAD: Voice Activity Detection (silero-vad)

    Example:
        >>> # Quality metrics
        >>> metric = AudioQualityMetric("NISQA", device="cuda")
        >>> scores = metric(audio, sample_rate)

        >>> # VAD
        >>> vad = AudioQualityMetric("VAD", device="cuda")
        >>> vad_result = vad(audio, sample_rate)
    """

    # Metrics supported by vyvodata
    VYVODATA_METRICS = {"NISQA", "DNSMOS"}

    def __init__(self, metric_name: str, device: str = "auto"):
        """
        Initialize the metric.

        Args:
            metric_name: Name of the metric (NISQA, DNSMOS, VAD)
            device: Compute device ("auto", "cuda", "cpu")
        """
        self.metric_name = metric_name.upper()
        self.device = device
        self._predictor: Optional[SpeechScorePredictor] = None
        self._vad_model = None
        self._is_loaded = False
        self.intrusive = False

    def load_model(self) -> None:
        """Load the metric model."""
        if self._is_loaded:
            return

        if self.metric_name in self.VYVODATA_METRICS:
            self._predictor = SpeechScorePredictor(
                metrics=[self.metric_name],
                device=self.device,
            )
        elif self.metric_name == "VAD":
            from silero_vad import load_silero_vad

            self._vad_model = load_silero_vad()

            # Move model to device
            if self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available()):
                self._vad_model = self._vad_model.to("cuda")
            else:
                self._vad_model = self._vad_model.to("cpu")

        self._is_loaded = True

    def compute(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Compute the metric for given audio.

        Args:
            audio: Audio signal as numpy array
            sample_rate: Sample rate of the audio
            reference: Reference audio (not used for these metrics)

        Returns:
            Dictionary containing metric scores

        Raises:
            ValueError: If unknown metric is requested
        """
        if not self._is_loaded:
            self.load_model()

        # Route to appropriate implementation
        if self.metric_name in self.VYVODATA_METRICS:
            return self._compute_quality(audio, sample_rate)
        elif self.metric_name == "VAD":
            return self._compute_vad(audio, sample_rate)
        else:
            raise ValueError(f"Unknown metric: {self.metric_name}. Supported: NISQA, DNSMOS, VAD")

    def _compute_quality(
        self, audio: np.ndarray, sample_rate: int
    ) -> Dict[str, Any]:
        """Compute quality metric score."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Save test audio
            test_path = tmpdir_path / "test.wav"
            sf.write(str(test_path), audio, sample_rate)

            # Compute scores
            scores = self._predictor(
                test_path=str(test_path),
                reference_path=None,
            )

        return scores

    def _compute_vad(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Compute VAD using silero-vad."""
        from silero_vad import get_speech_timestamps

        # Convert to torch tensor
        if isinstance(audio, np.ndarray):
            audio_tensor = torch.from_numpy(audio).float()
        else:
            audio_tensor = audio

        # Ensure audio is 1D
        if audio_tensor.dim() > 1:
            audio_tensor = audio_tensor.mean(dim=0)

        # Move to same device as model
        device = next(self._vad_model.parameters()).device
        audio_tensor = audio_tensor.to(device)

        # Get speech timestamps
        speech_timestamps = get_speech_timestamps(
            audio_tensor,
            self._vad_model,
            sampling_rate=sample_rate,
            return_seconds=True,
        )

        # Calculate speech ratio
        if speech_timestamps:
            total_speech_duration = sum(
                ts["end"] - ts["start"] for ts in speech_timestamps
            )
            total_duration = len(audio) / sample_rate
            speech_ratio = total_speech_duration / total_duration if total_duration > 0 else 0.0
        else:
            speech_ratio = 0.0

        return {
            "speech_ratio": float(speech_ratio),
            "speech_timestamps": speech_timestamps,
            "num_speech_segments": len(speech_timestamps),
        }

    def __call__(
        self,
        audio: np.ndarray,
        sample_rate: int,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Make the metric callable."""
        return self.compute(audio, sample_rate, reference)
