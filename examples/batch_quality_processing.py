#!/usr/bin/env python3
"""
Batch Audio Quality Processing Pipeline

A complete pipeline for processing large audio datasets with quality assessment,
transcription, and HuggingFace Hub integration.
"""

import gc
import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm


@dataclass
class ProcessingConfig:
    """Configuration for the batch processing pipeline."""

    audio_dir: Path = field(default_factory=lambda: Path("./audio"))
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    checkpoint_dir: Path = field(default_factory=lambda: Path("./checkpoints"))
    log_file: Path = field(default_factory=lambda: Path("./processing.log"))

    whisper_model: str = "jordand/whisper-d-v1a"
    whisper_batch_size: int = 16
    language: str = "en"

    nisqa_threshold: float = 3.0
    min_text_length: int = 5
    min_audio_duration: float = 1.0
    max_audio_duration: float = 30.0

    mega_batch_size: int = 500
    save_every: int = 50000
    num_workers: int = field(default_factory=lambda: min(16, cpu_count()))

    hf_repo: Optional[str] = None
    hf_private: bool = False

    def __post_init__(self):
        if isinstance(self.audio_dir, str):
            self.audio_dir = Path(self.audio_dir)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        if isinstance(self.checkpoint_dir, str):
            self.checkpoint_dir = Path(self.checkpoint_dir)
        if isinstance(self.log_file, str):
            self.log_file = Path(self.log_file)


@dataclass
class ProcessedSample:
    """Represents a processed audio sample."""

    original_path: str
    text: str
    mos_score: float
    duration: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessingStats:
    """Statistics for the processing pipeline."""

    total_files: int = 0
    processed: int = 0
    passed: int = 0
    failed_load: int = 0
    failed_quality: int = 0
    failed_transcription: int = 0
    failed_duration: int = 0


def setup_logging(log_file: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure logging for the pipeline."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


def load_audio(
    file_path: str,
    target_sr: int = 16000,
    min_duration: float = 1.0,
) -> Tuple[Optional[np.ndarray], int]:
    """Load and preprocess an audio file."""
    try:
        import librosa

        audio, sr = sf.read(file_path)

        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        duration = len(audio) / sr
        if duration < min_duration:
            return None, 0

        return audio.astype(np.float32), sr

    except Exception:
        return None, 0


def _load_audio_wrapper(args: Tuple[str, int, float]) -> Tuple[Optional[np.ndarray], int, str]:
    file_path, target_sr, min_duration = args
    audio, sr = load_audio(file_path, target_sr, min_duration)
    return audio, sr, file_path


def load_audio_parallel(
    file_paths: List[str],
    num_workers: int,
    target_sr: int = 16000,
    min_duration: float = 1.0,
) -> List[Tuple[np.ndarray, int, str]]:
    """Load multiple audio files in parallel."""
    args = [(fp, target_sr, min_duration) for fp in file_paths]

    with Pool(num_workers) as pool:
        results = pool.map(_load_audio_wrapper, args)

    return [(audio, sr, path) for audio, sr, path in results if audio is not None]


class FileCollector(ABC):
    """Abstract base class for file collection strategies."""

    @abstractmethod
    def collect(self, root_dir: Path) -> List[str]:
        pass


class RecursiveFileCollector(FileCollector):
    """Recursively collect audio files from directory tree."""

    def __init__(self, extensions: List[str] = None):
        self.extensions = extensions or [".mp3", ".wav", ".flac", ".ogg", ".m4a"]

    def collect(self, root_dir: Path) -> List[str]:
        files = []
        for ext in self.extensions:
            files.extend([str(f) for f in root_dir.rglob(f"*{ext}")])
        return sorted(files)


class NestedFileCollector(FileCollector):
    """Collect files from nested directory structure (root/subdir/subdir/file.ext)."""

    def __init__(self, extension: str = ".mp3"):
        self.extension = extension

    def collect(self, root_dir: Path) -> List[str]:
        files = []
        for subdir in sorted(root_dir.iterdir()):
            if not subdir.is_dir():
                continue
            inner_dir = subdir / subdir.name
            search_dir = inner_dir if inner_dir.exists() else subdir
            for audio_file in search_dir.glob(f"*{self.extension}"):
                files.append(str(audio_file))
        return files


class CheckpointManager:
    """Manages checkpoints for fault-tolerant processing."""

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(self, samples: List[ProcessedSample], checkpoint_id: int) -> Path:
        checkpoint_file = self.checkpoint_dir / f"checkpoint_{checkpoint_id:06d}.json"
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump([asdict(s) for s in samples], f, ensure_ascii=False, indent=2)
        return checkpoint_file

    def load_all(self) -> List[ProcessedSample]:
        samples = []
        for checkpoint_file in sorted(self.checkpoint_dir.glob("checkpoint_*.json")):
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                samples.extend([ProcessedSample(**d) for d in data])
        return samples

    def get_processed_paths(self) -> set:
        paths = set()
        for checkpoint_file in self.checkpoint_dir.glob("checkpoint_*.json"):
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    paths.add(item["original_path"])
        return paths

    def get_next_id(self) -> int:
        existing = list(self.checkpoint_dir.glob("checkpoint_*.json"))
        return len(existing)

    def clear(self) -> None:
        for checkpoint_file in self.checkpoint_dir.glob("checkpoint_*.json"):
            checkpoint_file.unlink()


class WhisperTranscriber:
    """Batched Whisper transcription with GPU acceleration."""

    def __init__(
        self,
        model_name: str = "jordand/whisper-d-v1a",
        language: str = "en",
        device: str = "cuda",
    ):
        self.model_name = model_name
        self.language = language
        self.device = device
        self.model = None
        self.processor = None

    def load(self) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        self.model.to(self.device)
        self.model.eval()

        try:
            self.model = torch.compile(self.model, mode="reduce-overhead")
        except Exception:
            pass

        self.processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    @torch.inference_mode()
    def transcribe_batch(
        self,
        audios: List[np.ndarray],
        sample_rate: int = 16000,
    ) -> List[str]:
        if not audios:
            return []

        inputs = self.processor(
            audios,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=self.language,
            task="transcribe",
        )

        generated_ids = self.model.generate(
            inputs["input_features"],
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=256,
        )

        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [t.strip() for t in texts]


class QualityScorer:
    """NISQA quality scoring."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None

    def load(self) -> None:
        from vyvo_audio_quality.metrics import NISQA

        self.model = NISQA(device=self.device)
        self.model.load_model()

    def score_batch(
        self,
        audios: List[np.ndarray],
        sample_rate: int = 16000,
    ) -> List[Dict[str, float]]:
        results = []
        for audio in audios:
            try:
                scores = self.model.compute(audio, sample_rate)
                results.append(scores)
            except Exception:
                results.append({"mos_pred": 0.0})
        return results


class DatasetPublisher:
    """Publish processed samples to HuggingFace Hub."""

    def __init__(
        self,
        output_dir: Path,
        repo_name: Optional[str] = None,
        private: bool = False,
    ):
        self.output_dir = output_dir
        self.repo_name = repo_name
        self.private = private

    def publish(
        self,
        samples: List[ProcessedSample],
        sample_rate: int = 16000,
    ) -> None:
        from datasets import Audio, Dataset

        self.output_dir.mkdir(parents=True, exist_ok=True)
        data = {"audio": [], "text": []}

        for i, sample in enumerate(tqdm(samples, desc="Preparing dataset")):
            try:
                audio, sr = load_audio(sample.original_path, target_sr=sample_rate)
                if audio is None:
                    continue

                wav_path = self.output_dir / f"audio_{i:08d}.wav"
                sf.write(str(wav_path), audio, sr)

                data["audio"].append(str(wav_path))
                data["text"].append(sample.text)
            except Exception:
                continue

        dataset = Dataset.from_dict(data)
        dataset = dataset.cast_column("audio", Audio(sampling_rate=sample_rate))

        if self.repo_name:
            dataset.push_to_hub(self.repo_name, private=self.private)


class BatchProcessor:
    """Main batch processing pipeline."""

    def __init__(
        self,
        config: ProcessingConfig,
        file_collector: Optional[FileCollector] = None,
    ):
        self.config = config
        self.file_collector = file_collector or RecursiveFileCollector()
        self.logger = setup_logging(config.log_file)
        self.checkpoint_manager = CheckpointManager(config.checkpoint_dir)
        self.stats = ProcessingStats()
        self.transcriber: Optional[WhisperTranscriber] = None
        self.scorer: Optional[QualityScorer] = None

    def setup(self) -> None:
        self.logger.info("=" * 60)
        self.logger.info("Batch Audio Quality Processing Pipeline")
        self.logger.info(f"Started: {datetime.now()}")
        self.logger.info("=" * 60)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"Device: {device}")

        if device == "cuda":
            self.logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            self.logger.info(f"GPU Memory: {mem_gb:.1f} GB")

        self.logger.info("Loading Whisper model...")
        self.transcriber = WhisperTranscriber(
            model_name=self.config.whisper_model,
            language=self.config.language,
            device=device,
        )
        self.transcriber.load()

        self.logger.info("Loading NISQA model...")
        self.scorer = QualityScorer(device=device)
        self.scorer.load()

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Setup complete")

    def process_batch(
        self,
        file_paths: List[str],
        progress_bar: tqdm,
    ) -> List[ProcessedSample]:
        results = []

        loaded = load_audio_parallel(
            file_paths,
            self.config.num_workers,
            min_duration=self.config.min_audio_duration,
        )

        failed_load = len(file_paths) - len(loaded)
        self.stats.failed_load += failed_load
        progress_bar.update(failed_load)

        if not loaded:
            return results

        audios = [item[0] for item in loaded]
        paths = [item[2] for item in loaded]

        valid_indices = []
        for i, audio in enumerate(audios):
            duration = len(audio) / 16000
            if duration <= self.config.max_audio_duration:
                valid_indices.append(i)
            else:
                self.stats.failed_duration += 1

        audios = [audios[i] for i in valid_indices]
        paths = [paths[i] for i in valid_indices]

        if not audios:
            progress_bar.update(len(loaded) - len(valid_indices))
            return results

        scores = self.scorer.score_batch(audios)

        good_indices = [
            i for i, s in enumerate(scores)
            if s.get("mos_pred", 0) >= self.config.nisqa_threshold
        ]

        failed_quality = len(audios) - len(good_indices)
        self.stats.failed_quality += failed_quality
        progress_bar.update(failed_quality)

        if not good_indices:
            return results

        good_audios = [audios[i] for i in good_indices]
        good_paths = [paths[i] for i in good_indices]
        good_scores = [scores[i] for i in good_indices]

        batch_size = self.config.whisper_batch_size

        for start in range(0, len(good_audios), batch_size):
            end = min(start + batch_size, len(good_audios))

            batch_audios = good_audios[start:end]
            batch_paths = good_paths[start:end]
            batch_scores = good_scores[start:end]

            try:
                texts = self.transcriber.transcribe_batch(batch_audios)

                for audio, path, score, text in zip(
                    batch_audios, batch_paths, batch_scores, texts
                ):
                    if text and len(text) >= self.config.min_text_length:
                        results.append(
                            ProcessedSample(
                                original_path=path,
                                text=text,
                                mos_score=float(score.get("mos_pred", 0)),
                                duration=float(len(audio) / 16000),
                                metadata={
                                    "noisiness": score.get("noi_pred"),
                                    "discontinuity": score.get("dis_pred"),
                                    "coloration": score.get("col_pred"),
                                    "loudness": score.get("loud_pred"),
                                },
                            )
                        )
                        self.stats.passed += 1
                    else:
                        self.stats.failed_transcription += 1

            except Exception as e:
                self.logger.warning(f"Transcription batch failed: {e}")
                self.stats.failed_transcription += len(batch_audios)

            progress_bar.update(end - start)

        return results

    def run(self) -> List[ProcessedSample]:
        self.setup()

        self.logger.info("Collecting audio files...")
        all_files = self.file_collector.collect(self.config.audio_dir)
        self.stats.total_files = len(all_files)
        self.logger.info(f"Found {len(all_files)} files")

        processed_paths = self.checkpoint_manager.get_processed_paths()
        self.logger.info(f"Already processed: {len(processed_paths)}")

        files_to_process = [f for f in all_files if f not in processed_paths]
        self.logger.info(f"Remaining: {len(files_to_process)}")

        if not files_to_process:
            self.logger.info("All files already processed!")
            return self._finalize()

        pending_samples = []
        checkpoint_id = self.checkpoint_manager.get_next_id()

        with tqdm(total=len(files_to_process), desc="Processing", unit="files") as pbar:
            for i in range(0, len(files_to_process), self.config.mega_batch_size):
                batch = files_to_process[i : i + self.config.mega_batch_size]
                batch_results = self.process_batch(batch, pbar)
                pending_samples.extend(batch_results)

                if len(pending_samples) >= self.config.save_every:
                    self.checkpoint_manager.save(pending_samples, checkpoint_id)
                    self.logger.info(
                        f"Checkpoint {checkpoint_id}: {len(pending_samples)} samples"
                    )
                    checkpoint_id += 1
                    pending_samples = []

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        if pending_samples:
            self.checkpoint_manager.save(pending_samples, checkpoint_id)

        return self._finalize()

    def _finalize(self) -> List[ProcessedSample]:
        self.logger.info("Loading all checkpoints...")
        all_samples = self.checkpoint_manager.load_all()
        self.logger.info(f"Total samples: {len(all_samples)}")

        if all_samples and self.config.hf_repo:
            self.logger.info(f"Publishing to {self.config.hf_repo}...")
            publisher = DatasetPublisher(
                output_dir=self.config.output_dir,
                repo_name=self.config.hf_repo,
                private=self.config.hf_private,
            )
            publisher.publish(all_samples)
            self.logger.info("Dataset published successfully!")

        self._log_stats()
        return all_samples

    def _log_stats(self) -> None:
        self.logger.info("=" * 60)
        self.logger.info("PROCESSING COMPLETE")
        self.logger.info("=" * 60)
        self.logger.info(f"Total files: {self.stats.total_files}")
        self.logger.info(f"Failed to load: {self.stats.failed_load}")
        self.logger.info(f"Failed duration: {self.stats.failed_duration}")
        self.logger.info(f"Failed quality: {self.stats.failed_quality}")
        self.logger.info(f"Failed transcription: {self.stats.failed_transcription}")
        self.logger.info(f"Passed: {self.stats.passed}")
        self.logger.info(f"Completed: {datetime.now()}")
        self.logger.info("=" * 60)
