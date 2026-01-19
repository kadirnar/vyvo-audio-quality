# vyvo-audio-quality

Professional audio quality analysis library with multiple metrics, parallel processing, and GPU acceleration.

## Features

- **Multiple Quality Metrics**: NISQA, DNSMOS, SQUIM, SRMR, VAD, and signal-based metrics
- **Parallel Processing**: ThreadPoolExecutor for CPU metrics, sequential GPU execution
- **Flexible Input**: Support for file paths, numpy arrays, and HuggingFace datasets
- **Audio Processing**: Built-in splitter, loader, and processor utilities
- **Device Management**: Automatic GPU/CPU detection and optimization

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          vyvo-audio-quality                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌───────────────┐                                                         │
│   │  Audio Input  │                                                         │
│   │  (file/array) │                                                         │
│   └───────┬───────┘                                                         │
│           │                                                                 │
│           ▼                                                                 │
│   ┌───────────────────────────────────────────────────────────────────┐    │
│   │                        Audio Module                                │    │
│   │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐               │    │
│   │  │   Loader    │  │  Processor  │  │  Splitter   │               │    │
│   │  │  (unified)  │  │ (resample)  │  │  (segment)  │               │    │
│   │  └─────────────┘  └─────────────┘  └─────────────┘               │    │
│   └───────────────────────────────────────────────────────────────────┘    │
│           │                                                                 │
│           ▼                                                                 │
│   ┌───────────────────────────────────────────────────────────────────┐    │
│   │                       Metrics Engine                               │    │
│   │                                                                    │    │
│   │   ┌─────────────────────────┐   ┌─────────────────────────┐      │    │
│   │   │      GPU Metrics        │   │      CPU Metrics        │      │    │
│   │   │     (Sequential)        │   │     (Parallel)          │      │    │
│   │   │  ┌───────┐ ┌───────┐   │   │  ┌───────┐ ┌───────┐   │      │    │
│   │   │  │ NISQA │ │ SQUIM │   │   │  │DNSMOS │ │ SRMR  │   │      │    │
│   │   │  └───────┘ └───────┘   │   │  └───────┘ └───────┘   │      │    │
│   │   │  ┌───────┐ ┌───────┐   │   │  ┌───────┐ ┌───────┐   │      │    │
│   │   │  │  VAD  │ │  AST  │   │   │  │  SNR  │ │ SSNR  │   │      │    │
│   │   │  └───────┘ └───────┘   │   │  └───────┘ └───────┘   │      │    │
│   │   └─────────────────────────┘   └─────────────────────────┘      │    │
│   └───────────────────────────────────────────────────────────────────┘    │
│           │                                                                 │
│           ▼                                                                 │
│   ┌───────────────────────────────────────────────────────────────────┐    │
│   │                      Pipeline Executor                             │    │
│   │  ┌─────────────────────────────────────────────────────────────┐  │    │
│   │  │  ThreadPoolExecutor (CPU)  │  Sequential Executor (GPU)     │  │    │
│   │  └─────────────────────────────────────────────────────────────┘  │    │
│   └───────────────────────────────────────────────────────────────────┘    │
│           │                                                                 │
│           ▼                                                                 │
│   ┌───────────────────────────────────────────────────────────────────┐    │
│   │                        Analysis Results                            │    │
│   │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐               │    │
│   │  │   Scores    │  │   Summary   │  │    JSON     │               │    │
│   │  │  (per-metric)│  │ (aggregated)│  │   Export    │               │    │
│   │  └─────────────┘  └─────────────┘  └─────────────┘               │    │
│   └───────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐  │
│   │                         Core Module                                  │  │
│   │      Device Manager (CUDA/CPU auto-detection)  │  MetricBase        │  │
│   └─────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Installation

```bash
# From GitLab
pip install git+https://gitlab.com/vyvo-labs/vyvo-audio-quality.git

# With VyvoData support (recommended)
pip install "vyvo-audio-quality[vyvodata] @ git+https://gitlab.com/vyvo-labs/vyvo-audio-quality.git"

# Development
pip install -e ".[dev]"
```

## Quick Start

### Basic Usage

```python
from vyvo_audio_quality import QualityAnalyzer

# Initialize analyzer with default metrics
analyzer = QualityAnalyzer(metrics=["NISQA", "DNSMOS", "VAD"])

# Analyze audio file
result = analyzer.analyze("audio.wav")

# Access results
print(f"Overall Quality: {result.summary['overall_quality']}")
print(f"Quality Grade: {result.summary['quality_grade']}")
print(f"Speech Ratio: {result.summary['speech_ratio']}")

# Get detailed metrics
for metric_name, scores in result.metrics.items():
    print(f"{metric_name}: {scores}")
```

### Using Individual Metrics

```python
from vyvo_audio_quality.metrics import NISQA, DNSMOS, VAD
import soundfile as sf

# Load audio
audio, sr = sf.read("audio.wav")

# NISQA - MOS prediction
nisqa = NISQA(device="cuda")
scores = nisqa(audio, sr)
print(f"NISQA MOS: {scores['mos_pred']}")

# DNSMOS - Microsoft DNS-MOS
dnsmos = DNSMOS()
scores = dnsmos(audio, sr)
print(f"DNSMOS Overall: {scores['OVRL']}")

# VAD - Voice Activity Detection
vad = VAD(device="cuda")
result = vad(audio, sr)
print(f"Speech Ratio: {result['speech_ratio']}")
```

### Parallel Processing

```python
from vyvo_audio_quality.pipeline import MetricExecutor
from vyvo_audio_quality.metrics import NISQA, DNSMOS, SRMR, VAD

# Create executor with 4 CPU workers
executor = MetricExecutor(cpu_workers=4)

# Register metrics
executor.register_metric("NISQA", NISQA(device="cuda"))
executor.register_metric("DNSMOS", DNSMOS())
executor.register_metric("SRMR", SRMR())
executor.register_metric("VAD", VAD(device="cuda"))

# Execute all metrics (CPU metrics run in parallel)
results = executor.execute(audio, sample_rate=16000)

for name, result in results.items():
    if result.success:
        print(f"{name}: {result.scores}")
    else:
        print(f"{name} failed: {result.error}")
```

### Audio Splitting

```python
from vyvo_audio_quality.audio import AudioSplitter, SegmentInfo

# Create splitter
splitter = AudioSplitter(
    output_dir="./segments",
    max_workers=8,
    output_format="wav"
)

# Split by fixed duration
results = splitter.split_by_duration(
    "long_audio.wav",
    segment_duration=10.0,
    min_duration=3.0
)

# Or split by custom segments
segments = [
    SegmentInfo(index=0, start_time=0.0, end_time=5.0),
    SegmentInfo(index=1, start_time=5.0, end_time=10.0),
]
results = splitter.split_file("audio.wav", segments)
```

## Available Metrics

### Non-Intrusive (No Reference Needed)

| Metric | Description | Device | Output |
|--------|-------------|--------|--------|
| **NISQA** | CNN-LSTM MOS prediction | GPU | MOS (1-5), noisiness, discontinuity, coloration, loudness |
| **DNSMOS** | Microsoft DNS-MOS | CPU | Overall, signal, background, P.808 MOS |
| **SQUIM** | TorchAudio quality measures | GPU | STOI, PESQ, SI-SDR estimates |
| **SRMR** | Speech-to-reverberation ratio | CPU | SRMR score |
| **VAD** | Voice Activity Detection | GPU | Speech ratio, segments, duration |
| **ASTClassifier** | Music/Speech classification | GPU | Music score, speech score, classification |

### Intrusive (Reference Required)

| Metric | Description | Device | Output |
|--------|-------------|--------|--------|
| **SNR** | Signal-to-Noise Ratio | CPU | SNR in dB |
| **SSNR** | Segmental SNR | CPU | SSNR in dB, std, frame count |
| **SISDR** | Scale-Invariant SDR | CPU | SI-SDR in dB |

## Project Structure

```
vyvo-audio-quality/
├── src/vyvo_audio_quality/
│   ├── __init__.py
│   ├── core/
│   │   ├── device.py          # GPU/CPU management
│   │   └── base.py            # MetricBase class
│   ├── audio/
│   │   ├── loader.py          # Unified audio loading
│   │   ├── processor.py       # Resampling, normalization
│   │   └── splitter.py        # Audio segmentation
│   ├── metrics/
│   │   ├── nisqa.py           # NISQA metric
│   │   ├── dnsmos.py          # DNSMOS metric
│   │   ├── squim.py           # SQUIM metric
│   │   ├── vad.py             # VAD metric
│   │   ├── srmr.py            # SRMR metric
│   │   ├── signal.py          # SNR, SSNR, SISDR
│   │   └── ast_classifier.py  # Music/Speech classifier
│   └── pipeline/
│       ├── executor.py        # Parallel execution
│       └── analyzer.py        # Main analysis pipeline
├── tests/
├── pyproject.toml
├── .gitlab-ci.yml
└── README.md
```

## Configuration

### Environment Variables

```bash
# Number of CPU workers for parallel metrics
export QUALITY_CPU_WORKERS=4

# Number of workers for audio splitting
export AUDIO_SPLIT_WORKERS=8
```

### Device Selection

```python
from vyvo_audio_quality.core import get_device, get_device_info

# Auto-select best device
device = get_device("auto")  # CUDA > CPU (MPS disabled)

# Force specific device
device = get_device("cuda")
device = get_device("cpu")

# Get device info
info = get_device_info()
print(info)
# {'cuda_available': True, 'mps_available': False, 'selected': 'cuda',
#  'cuda_device_name': 'NVIDIA A100', 'cuda_memory_gb': 40.0}
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Format code
black src/
ruff check src/ --fix

# Type checking
mypy src/
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Credits

- [VyvoData](https://github.com/Vyvo-Labs/VyvoData) - Core metrics implementation
- [NISQA](https://github.com/gabrielmittag/NISQA) - Speech quality assessment
- [Silero VAD](https://github.com/snakers4/silero-vad) - Voice activity detection
- [TorchAudio](https://pytorch.org/audio/) - SQUIM implementation
