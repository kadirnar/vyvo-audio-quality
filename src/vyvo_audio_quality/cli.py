"""CLI interface for vyvo-audio-quality."""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from vyvo_audio_quality.utils.device import get_device_info
from vyvo_audio_quality.pipeline.analyzer import QualityAnalyzer


def main(args: Optional[List[str]] = None) -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="vyvo-quality",
        description="Audio quality analysis tool",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze audio quality")
    analyze_parser.add_argument(
        "audio_path",
        type=str,
        help="Path to audio file",
    )
    analyze_parser.add_argument(
        "-m", "--metrics",
        nargs="+",
        default=["NISQA", "DNSMOS", "VAD"],
        help="Metrics to compute (default: NISQA DNSMOS VAD)",
    )
    analyze_parser.add_argument(
        "-d", "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto)",
    )
    analyze_parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output JSON file path",
    )
    analyze_parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )

    # Info command
    info_parser = subparsers.add_parser("info", help="Show device information")

    # Version command
    version_parser = subparsers.add_parser("version", help="Show version")

    parsed_args = parser.parse_args(args)

    if parsed_args.command == "analyze":
        return cmd_analyze(parsed_args)
    elif parsed_args.command == "info":
        return cmd_info(parsed_args)
    elif parsed_args.command == "version":
        return cmd_version(parsed_args)
    else:
        parser.print_help()
        return 0


def cmd_analyze(args) -> int:
    """Handle analyze command."""
    audio_path = Path(args.audio_path)

    if not audio_path.exists():
        print(f"Error: File not found: {audio_path}", file=sys.stderr)
        return 1

    # Initialize analyzer
    analyzer = QualityAnalyzer(
        metrics=args.metrics,
        device=args.device,
    )

    # Analyze
    print(f"Analyzing: {audio_path}")
    print(f"Metrics: {', '.join(args.metrics)}")
    print(f"Device: {args.device}")
    print("-" * 50)

    result = analyzer.analyze(str(audio_path))

    if args.json or args.output:
        output = result.to_json(indent=2)

        if args.output:
            with open(args.output, "w") as f:
                f.write(output)
            print(f"Results saved to: {args.output}")
        else:
            print(output)
    else:
        # Pretty print results
        print(f"\nDuration: {result.duration_seconds:.2f}s")
        print(f"Sample Rate: {result.sample_rate} Hz")

        print("\n--- Summary ---")
        for key, value in result.summary.items():
            if value is not None:
                if isinstance(value, float):
                    print(f"  {key}: {value:.3f}")
                else:
                    print(f"  {key}: {value}")

        print("\n--- Detailed Metrics ---")
        for metric_name, scores in result.metrics.items():
            print(f"\n  {metric_name}:")
            if isinstance(scores, dict):
                for key, value in scores.items():
                    if isinstance(value, (int, float)):
                        print(f"    {key}: {value:.4f}")
                    elif isinstance(value, list) and len(value) <= 5:
                        print(f"    {key}: {value}")
                    elif isinstance(value, list):
                        print(f"    {key}: [{len(value)} items]")

        if result.errors:
            print("\n--- Errors ---")
            for error in result.errors:
                print(f"  - {error}")

    return 0 if result.success else 1


def cmd_info(args) -> int:
    """Handle info command."""
    info = get_device_info()

    print("Device Information:")
    print("-" * 30)
    for key, value in info.items():
        print(f"  {key}: {value}")

    return 0


def cmd_version(args) -> int:
    """Handle version command."""
    from vyvo_audio_quality import __version__

    print(f"vyvo-audio-quality {__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
