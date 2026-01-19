#!/usr/bin/env python3
"""Basic usage example for vyvo-audio-quality."""

import numpy as np


def generate_test_audio(duration: float = 3.0, sample_rate: int = 16000):
    """Generate a test audio signal."""
    t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
    # Simple sine wave with some noise
    audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))
    return audio.astype(np.float32), sample_rate


def example_basic_analysis():
    """Example: Basic quality analysis."""
    print("=" * 50)
    print("Example 1: Basic Quality Analysis")
    print("=" * 50)

    from vyvo_audio_quality import QualityAnalyzer

    # Generate test audio
    audio, sr = generate_test_audio()

    # Initialize analyzer (using only signal metrics for this example)
    # For full metrics, you need VyvoData installed
    analyzer = QualityAnalyzer(metrics=["SNR", "SSNR", "SISDR"])

    # Note: These metrics require reference audio
    # For non-intrusive metrics, use NISQA, DNSMOS, etc.
    print("Note: SNR/SSNR/SISDR require reference audio.")
    print("For non-intrusive analysis, use NISQA, DNSMOS, SQUIM, VAD.")


def example_individual_metrics():
    """Example: Using individual metrics."""
    print("\n" + "=" * 50)
    print("Example 2: Individual Metrics")
    print("=" * 50)

    from vyvo_audio_quality.metrics import SNR, SSNR, SISDR

    # Generate test audio
    audio, sr = generate_test_audio()
    reference = audio.copy()  # Use same audio as reference for demo

    # SNR
    snr_metric = SNR()
    snr_result = snr_metric(audio, sr, reference=reference)
    print(f"SNR: {snr_result['snr_db']:.2f} dB")

    # SSNR
    ssnr_metric = SSNR()
    ssnr_result = ssnr_metric(audio, sr, reference=reference)
    print(f"SSNR: {ssnr_result['ssnr_db']:.2f} dB")

    # SI-SDR
    sisdr_metric = SISDR()
    sisdr_result = sisdr_metric(audio, sr, reference=reference)
    print(f"SI-SDR: {sisdr_result['si_sdr_db']:.2f} dB")


def example_device_info():
    """Example: Check device information."""
    print("\n" + "=" * 50)
    print("Example 3: Device Information")
    print("=" * 50)

    from vyvo_audio_quality import get_device, get_device_info

    device = get_device("auto")
    print(f"Selected device: {device}")

    info = get_device_info()
    for key, value in info.items():
        print(f"  {key}: {value}")


def example_audio_processing():
    """Example: Audio processing utilities."""
    print("\n" + "=" * 50)
    print("Example 4: Audio Processing")
    print("=" * 50)

    from vyvo_audio_quality.audio import AudioProcessor

    # Generate test audio
    audio, sr = generate_test_audio(duration=5.0)

    processor = AudioProcessor(target_sr=16000)

    # Get audio info
    duration = processor.compute_duration(audio, sr)
    rms = processor.compute_rms(audio)
    peak = processor.compute_peak(audio)

    print(f"Duration: {duration:.2f} seconds")
    print(f"RMS: {rms:.4f}")
    print(f"Peak: {peak:.4f}")

    # Normalize
    normalized = processor.normalize(audio, target_db=-20)
    normalized_rms = processor.compute_rms(normalized)
    print(f"Normalized RMS: {normalized_rms:.4f}")


if __name__ == "__main__":
    example_basic_analysis()
    example_individual_metrics()
    example_device_info()
    example_audio_processing()

    print("\n" + "=" * 50)
    print("Examples completed!")
    print("=" * 50)
