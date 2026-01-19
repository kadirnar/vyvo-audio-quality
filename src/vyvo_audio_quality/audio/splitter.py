"""Audio splitter for segmenting audio files."""

import logging
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Max parallel ffmpeg processes
MAX_WORKERS = int(os.environ.get("AUDIO_SPLIT_WORKERS", "8"))


@dataclass
class SegmentInfo:
    """Information about an audio segment."""

    index: int
    start_time: float
    end_time: float
    text: Optional[str] = None
    speaker: Optional[str] = None
    segment_type: str = "speech"
    confidence: Optional[float] = None

    @property
    def duration(self) -> float:
        """Get segment duration in seconds."""
        return self.end_time - self.start_time


@dataclass
class SegmentResult:
    """Result of a segment split operation."""

    segment: SegmentInfo
    file_path: Path
    file_size: int
    success: bool
    error: Optional[str] = None


class AudioSplitter:
    """
    Audio splitter for segmenting audio files.

    Supports:
        - Time-based splitting
        - Parallel ffmpeg processing
        - Multiple output formats
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "./segments",
        max_workers: int = MAX_WORKERS,
        output_format: str = "wav",
        copy_codec: bool = False,
    ):
        """
        Initialize the audio splitter.

        Args:
            output_dir: Directory to save segments
            max_workers: Maximum parallel ffmpeg processes
            output_format: Output format (wav, mp3, flac)
            copy_codec: Use stream copy (lossless but may fail for some formats)
        """
        self.output_dir = Path(output_dir)
        self.max_workers = max_workers
        self.output_format = output_format
        self.copy_codec = copy_codec

    def split_file(
        self,
        audio_path: Union[str, Path],
        segments: List[SegmentInfo],
        prefix: str = "segment",
    ) -> List[SegmentResult]:
        """
        Split an audio file into segments.

        Args:
            audio_path: Path to input audio file
            segments: List of segments to extract
            prefix: Prefix for output filenames

        Returns:
            List of SegmentResult objects
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Prepare jobs
        jobs = []
        for seg in segments:
            output_filename = f"{prefix}_{seg.index:04d}.{self.output_format}"
            output_path = self.output_dir / output_filename
            jobs.append((seg, output_path))

        results = []

        # Process in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_seg = {
                executor.submit(
                    self._split_single_segment,
                    str(audio_path),
                    str(output_path),
                    seg.start_time,
                    seg.end_time,
                ): (seg, output_path)
                for seg, output_path in jobs
            }

            for future in as_completed(future_to_seg):
                seg, output_path = future_to_seg[future]
                try:
                    success, path, size, error = future.result()
                    results.append(
                        SegmentResult(
                            segment=seg,
                            file_path=Path(path),
                            file_size=size,
                            success=success,
                            error=error,
                        )
                    )
                except Exception as e:
                    logger.warning(f"Segment {seg.index} failed: {e}")
                    results.append(
                        SegmentResult(
                            segment=seg,
                            file_path=output_path,
                            file_size=0,
                            success=False,
                            error=str(e),
                        )
                    )

        # Sort by segment index
        results.sort(key=lambda x: x.segment.index)
        return results

    def split_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        segments: List[SegmentInfo],
        prefix: str = "segment",
    ) -> List[SegmentResult]:
        """
        Split an audio array into segments.

        Args:
            audio: Audio array
            sample_rate: Sample rate
            segments: List of segments to extract
            prefix: Prefix for output filenames

        Returns:
            List of SegmentResult objects
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for seg in segments:
            start_sample = int(seg.start_time * sample_rate)
            end_sample = int(seg.end_time * sample_rate)

            # Ensure bounds
            start_sample = max(0, start_sample)
            end_sample = min(len(audio), end_sample)

            segment_audio = audio[start_sample:end_sample]

            output_filename = f"{prefix}_{seg.index:04d}.{self.output_format}"
            output_path = self.output_dir / output_filename

            try:
                sf.write(str(output_path), segment_audio, sample_rate)
                file_size = output_path.stat().st_size

                results.append(
                    SegmentResult(
                        segment=seg,
                        file_path=output_path,
                        file_size=file_size,
                        success=True,
                    )
                )
            except Exception as e:
                logger.warning(f"Segment {seg.index} failed: {e}")
                results.append(
                    SegmentResult(
                        segment=seg,
                        file_path=output_path,
                        file_size=0,
                        success=False,
                        error=str(e),
                    )
                )

        return results

    def split_by_duration(
        self,
        audio_path: Union[str, Path],
        segment_duration: float = 10.0,
        min_duration: float = 1.0,
        prefix: str = "segment",
    ) -> List[SegmentResult]:
        """
        Split audio file into fixed-duration segments.

        Args:
            audio_path: Path to input audio file
            segment_duration: Target segment duration in seconds
            min_duration: Minimum duration for last segment
            prefix: Prefix for output filenames

        Returns:
            List of SegmentResult objects
        """
        audio_path = Path(audio_path)

        # Get audio duration
        info = sf.info(str(audio_path))
        total_duration = info.duration

        # Generate segments
        segments = []
        idx = 0
        current_time = 0.0

        while current_time < total_duration:
            end_time = min(current_time + segment_duration, total_duration)

            # Skip if remaining duration is too short
            if end_time - current_time < min_duration and idx > 0:
                # Extend previous segment
                if segments:
                    segments[-1].end_time = total_duration
                break

            segments.append(
                SegmentInfo(
                    index=idx,
                    start_time=current_time,
                    end_time=end_time,
                )
            )

            current_time = end_time
            idx += 1

        return self.split_file(audio_path, segments, prefix)

    def _split_single_segment(
        self,
        input_path: str,
        output_path: str,
        start_time: float,
        end_time: float,
    ) -> Tuple[bool, str, int, Optional[str]]:
        """
        Split a single segment using ffmpeg.

        Returns:
            Tuple of (success, output_path, file_size, error_message)
        """
        duration = end_time - start_time

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(start_time),
            "-i",
            input_path,
            "-t",
            str(duration),
            "-map",
            "0:a",
        ]

        if self.copy_codec:
            cmd.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
        else:
            # Re-encode based on output format
            if output_path.endswith(".mp3"):
                cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k"])
            elif output_path.endswith(".flac"):
                cmd.extend(["-c:a", "flac"])
            else:  # wav
                cmd.extend(["-c:a", "pcm_s16le"])

        cmd.append(output_path)

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60
            )

            if result.returncode == 0 and os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                if file_size > 0:
                    return (True, output_path, file_size, None)

            # If copy failed, retry with re-encoding
            if self.copy_codec:
                return self._split_single_segment_reencode(
                    input_path, output_path, start_time, end_time
                )

            return (False, output_path, 0, result.stderr or "Unknown error")

        except subprocess.TimeoutExpired:
            return (False, output_path, 0, "Timeout")
        except Exception as e:
            return (False, output_path, 0, str(e))

    def _split_single_segment_reencode(
        self,
        input_path: str,
        output_path: str,
        start_time: float,
        end_time: float,
    ) -> Tuple[bool, str, int, Optional[str]]:
        """Retry splitting with re-encoding."""
        duration = end_time - start_time

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(start_time),
            "-i",
            input_path,
            "-t",
            str(duration),
            "-map",
            "0:a",
        ]

        if output_path.endswith(".mp3"):
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k"])
        elif output_path.endswith(".flac"):
            cmd.extend(["-c:a", "flac"])
        else:
            cmd.extend(["-c:a", "pcm_s16le"])

        cmd.append(output_path)

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60
            )

            if result.returncode == 0 and os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                if file_size > 0:
                    return (True, output_path, file_size, None)

            return (False, output_path, 0, result.stderr or "Unknown error")

        except Exception as e:
            return (False, output_path, 0, str(e))


def split_audio(
    audio_path: Union[str, Path],
    segments: List[SegmentInfo],
    output_dir: Union[str, Path] = "./segments",
    prefix: str = "segment",
    max_workers: int = MAX_WORKERS,
) -> List[SegmentResult]:
    """
    Convenience function to split audio file.

    Args:
        audio_path: Path to input audio file
        segments: List of segments to extract
        output_dir: Directory to save segments
        prefix: Prefix for output filenames
        max_workers: Maximum parallel processes

    Returns:
        List of SegmentResult objects
    """
    splitter = AudioSplitter(output_dir=output_dir, max_workers=max_workers)
    return splitter.split_file(audio_path, segments, prefix)
