"""Smart audio segmentation using word-level timestamps."""

import re
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Audio events that get converted to standardized tags and embedded in speech
EMBEDDED_EVENTS = {
    "laughter": "<laugh>",
    "laughing": "<laugh>",
    "laugh": "<laugh>",
    "laughs": "<laugh>",
    "chuckle": "<chuckle>",
    "chuckling": "<chuckle>",
    "sigh": "<sigh>",
    "sighing": "<sigh>",
    "cough": "<cough>",
    "coughing": "<cough>",
    "sniffle": "<sniffle>",
    "sniffling": "<sniffle>",
    "groan": "<groan>",
    "groaning": "<groan>",
    "yawn": "<yawn>",
    "yawning": "<yawn>",
    "gasp": "<gasp>",
    "gasping": "<gasp>",
    "breath": "<breath>",
    "breathing": "<breath>",
    "clearing throat": "<clear_throat>",
    "clears throat": "<clear_throat>",
    "throat clearing": "<clear_throat>",
}

# Patterns to detect audio events in brackets or parentheses
AUDIO_EVENT_PATTERN_BRACKETS = re.compile(r"\[([^\]]+)\]")
AUDIO_EVENT_PATTERN_PARENS = re.compile(r"\(([^)]+)\)")


@dataclass
class SmartSegment:
    """A smart segment with word-level boundaries."""

    index: int
    start_time: float
    end_time: float
    text: str
    speaker: str
    word_count: int
    segment_type: str  # speech, audio_event
    confidence: Optional[float] = None

    @property
    def duration(self) -> float:
        """Get segment duration in seconds."""
        return self.end_time - self.start_time


def normalize_speaker_id(
    speaker: Optional[str], episode_id: Optional[int] = None
) -> str:
    """
    Normalize speaker IDs from different formats and make them unique per episode.

    Whisper format: SPEAKER_00, SPEAKER_01, etc.
    Scribe format: speaker_0, speaker_1, etc.

    Returns: {episode_id}_speaker_{num} (e.g., "71_speaker_0")
    """
    if not speaker:
        speaker_num = "0"
    else:
        speaker = speaker.strip().lower()

        # Extract speaker number
        if speaker.startswith("speaker_"):
            num = speaker[8:]
            if num.isdigit():
                speaker_num = str(int(num))  # Remove leading zeros
            else:
                speaker_num = num
        else:
            speaker_num = speaker

    # Include episode_id prefix if provided
    if episode_id is not None:
        return f"{episode_id}_speaker_{speaker_num}"
    else:
        return f"speaker_{speaker_num}"


def is_sentence_boundary(text: str) -> bool:
    """Check if text ends with sentence-ending punctuation.

    Works for most languages that use ., !, ? as sentence terminators.
    """
    text = text.strip()
    # Common sentence-ending patterns across languages
    return text.endswith(
        (".", "!", "?", '..."', '."', '!"', '?"', "。", "！", "？")
    )


def is_clause_boundary(text: str) -> bool:
    """Check if text ends with clause-ending punctuation."""
    text = text.strip()
    return text.endswith((",", ";", ":", " -", " –", " —"))


def normalize_audio_event(text: str) -> Tuple[Optional[str], bool]:
    """
    Check if text is an audio event and normalize it.

    Returns:
        Tuple of (normalized_tag, is_embedded)
        - normalized_tag: The standardized tag like <laugh>, or None if not an event
        - is_embedded: True if should be embedded in speech, False if separate segment
    """
    # Try brackets first, then parentheses
    match = AUDIO_EVENT_PATTERN_BRACKETS.search(text)
    if not match:
        match = AUDIO_EVENT_PATTERN_PARENS.search(text)
    if not match:
        return None, False

    event_text = match.group(1).lower().strip()

    # Check if it's an embedded event
    for pattern, tag in EMBEDDED_EVENTS.items():
        if pattern in event_text:
            return tag, True

    # Other events become separate segments
    return f"[{event_text}]", False


def build_smart_segments(
    words: List[dict],
    min_duration: float = 3.0,
    max_duration: float = 15.0,
    target_duration: float = 10.0,
    model_name: str = "",
    episode_id: Optional[int] = None,
    transcription_segments: Optional[List[dict]] = None,
) -> List[SmartSegment]:
    """
    Build smart segments from word-level data.

    Args:
        words: List of word dicts with keys: text/word, start, end, speaker (optional)
        min_duration: Minimum segment duration (3s default)
        max_duration: Maximum segment duration (15s default)
        target_duration: Target duration for natural splits (10s default)
        model_name: Transcription model name (used to apply Whisper offset)
        episode_id: Episode ID to prefix speaker IDs for uniqueness
        transcription_segments: Original transcription segments with speaker info

    Returns:
        List of SmartSegment objects
    """
    # Apply 100ms offset for Whisper transcriptions
    is_whisper = "whisper" in model_name.lower() if model_name else False
    whisper_offset = 0.1 if is_whisper else 0.0

    if not words:
        return []

    # Check if words have speaker data
    words_have_speakers = any(
        w.get("speaker") or w.get("speaker_id") for w in words[:20]
    )

    segments: List[SmartSegment] = []
    current_words: List[dict] = []
    current_speaker: Optional[str] = None
    current_start: Optional[float] = None
    segment_index = 0

    def get_word_text(word: dict) -> str:
        """Extract text from word dict."""
        return word.get("text", word.get("word", "")).strip()

    def find_speaker_from_segments(word_start: float) -> Optional[str]:
        """Find speaker from transcription segments based on word timestamp."""
        if not transcription_segments:
            return None
        for seg in transcription_segments:
            seg_start = float(seg.get("start", 0))
            seg_end = float(seg.get("end", 0))
            if seg_start <= word_start <= seg_end:
                return seg.get("speaker")
        return None

    def get_word_speaker(word: dict) -> str:
        """Extract and normalize speaker from word dict."""
        speaker = word.get("speaker") or word.get("speaker_id")
        if not speaker and not words_have_speakers and transcription_segments:
            word_start = float(word.get("start", 0))
            speaker = find_speaker_from_segments(word_start)
        return normalize_speaker_id(speaker, episode_id)

    def get_word_start(word: dict) -> float:
        return float(word.get("start", 0))

    def get_word_end(word: dict) -> float:
        return float(word.get("end", 0))

    def get_word_confidence(word: dict) -> Optional[float]:
        conf = word.get("confidence", word.get("probability"))
        return float(conf) if conf is not None else None

    def get_word_type(word: dict) -> str:
        return word.get("type", "word")

    def finalize_segment() -> Optional[SmartSegment]:
        """Create a segment from accumulated words."""
        nonlocal segment_index

        if not current_words:
            return None

        text_parts = []
        total_confidence = 0.0
        confidence_count = 0

        for w in current_words:
            word_text = get_word_text(w)

            # Check for audio events
            tag, is_embedded = normalize_audio_event(word_text)
            if tag and is_embedded:
                text_parts.append(tag)
            elif tag and not is_embedded:
                text_parts.append(tag)
            else:
                text_parts.append(word_text)

            conf = get_word_confidence(w)
            if conf is not None:
                total_confidence += conf
                confidence_count += 1

        text = " ".join(text_parts).strip()
        text = re.sub(r"\s+", " ", text)

        if not text:
            return None

        start_time = get_word_start(current_words[0]) - whisper_offset
        start_time = max(0.0, start_time)
        end_time = get_word_end(current_words[-1])

        word_count = len(
            [p for p in text_parts if not p.startswith("<") and not p.startswith("[")]
        )

        avg_confidence = (
            total_confidence / confidence_count if confidence_count > 0 else None
        )

        seg = SmartSegment(
            index=segment_index,
            start_time=start_time,
            end_time=end_time,
            text=text,
            speaker=current_speaker or "speaker_0",
            word_count=word_count,
            segment_type="speech",
            confidence=avg_confidence,
        )
        segment_index += 1
        return seg

    for word_idx, word in enumerate(words):
        word_text = get_word_text(word)
        word_speaker = get_word_speaker(word)
        word_start = get_word_start(word)
        word_end = get_word_end(word)
        word_type = get_word_type(word)

        # Skip empty words and spacing
        if not word_text or not word_text.strip() or word_type == "spacing":
            continue

        # Handle oversized "words" (Thai, Chinese, Japanese)
        word_duration = word_end - word_start
        if word_duration > max_duration:
            if current_words:
                seg = finalize_segment()
                if seg:
                    segments.append(seg)
                current_words = []
                current_start = None
                current_speaker = None

            logger.warning(
                f"Oversized word detected ({word_duration:.1f}s > {max_duration}s). "
                f"Text preview: {word_text[:50]}..."
            )

            start_time = max(0.0, word_start - whisper_offset)
            segments.append(
                SmartSegment(
                    index=segment_index,
                    start_time=start_time,
                    end_time=word_end,
                    text=word_text,
                    speaker=word_speaker,
                    word_count=len(word_text.split()),
                    segment_type="speech",
                    confidence=get_word_confidence(word),
                )
            )
            segment_index += 1
            continue

        # Check if this is an audio event
        is_audio_event = word_type == "audio_event"
        tag, is_embedded = normalize_audio_event(word_text)

        if is_audio_event and not tag:
            tag = f"[{word_text.strip('()[]')}]"
            is_embedded = False

        if tag and not is_embedded:
            seg = finalize_segment()
            if seg:
                segments.append(seg)
            current_words = []
            current_speaker = None
            current_start = None

            event_start = max(0.0, word_start - whisper_offset)
            segments.append(
                SmartSegment(
                    index=segment_index,
                    start_time=event_start,
                    end_time=word_end,
                    text=tag,
                    speaker=word_speaker,
                    word_count=0,
                    segment_type="audio_event",
                )
            )
            segment_index += 1
            continue

        # Speaker change - start new segment
        if current_speaker is not None and word_speaker != current_speaker:
            seg = finalize_segment()
            if seg:
                segments.append(seg)
            current_words = []
            current_start = None

        # Initialize segment
        if current_start is None:
            current_start = word_start
            current_speaker = word_speaker

        # Check if adding this word would exceed max duration
        potential_duration = word_end - current_start

        max_with_buffer = max_duration + 6.0
        if current_words and potential_duration > max_duration:
            if is_sentence_boundary(word_text) and potential_duration <= max_with_buffer:
                current_words.append(word)
                seg = finalize_segment()
                if seg:
                    segments.append(seg)
                current_words = []
                current_start = None
                current_speaker = None
                continue

            # Look ahead for a sentence boundary
            found_boundary = False
            for lookahead in range(1, 6):
                if word_idx + lookahead >= len(words):
                    break
                future_word = words[word_idx + lookahead]
                future_text = get_word_text(future_word)
                future_end = get_word_end(future_word)
                future_duration = future_end - current_start

                if future_duration > max_with_buffer:
                    break
                if get_word_speaker(future_word) != current_speaker:
                    break

                if is_sentence_boundary(future_text):
                    found_boundary = True
                    break

            if not found_boundary:
                best_split_idx = None

                for i in range(len(current_words) - 1, -1, -1):
                    w_text = get_word_text(current_words[i])
                    if is_sentence_boundary(w_text):
                        best_split_idx = i
                        break

                if best_split_idx is None:
                    for i in range(len(current_words) - 1, -1, -1):
                        w_text = get_word_text(current_words[i])
                        if is_clause_boundary(w_text):
                            best_split_idx = i
                            break

                if best_split_idx is not None and best_split_idx < len(current_words) - 1:
                    words_for_segment = current_words[: best_split_idx + 1]
                    words_for_next = current_words[best_split_idx + 1 :]

                    current_words = words_for_segment
                    seg = finalize_segment()
                    if seg:
                        segments.append(seg)

                    current_words = words_for_next
                    if current_words:
                        current_start = get_word_start(current_words[0])
                        current_speaker = get_word_speaker(current_words[0])
                    else:
                        current_start = word_start
                        current_speaker = word_speaker
                else:
                    seg = finalize_segment()
                    if seg:
                        segments.append(seg)
                    current_words = []
                    current_start = word_start
                    current_speaker = word_speaker

        # Add word to current segment
        current_words.append(word)

        current_duration = word_end - current_start

        should_split = False

        if current_duration >= target_duration and is_sentence_boundary(word_text):
            should_split = True
        elif current_duration >= min_duration and is_sentence_boundary(word_text):
            if current_duration >= min_duration * 1.5:
                should_split = True

        if should_split:
            seg = finalize_segment()
            if seg:
                segments.append(seg)
            current_words = []
            current_speaker = None
            current_start = None

    # Finalize last segment
    seg = finalize_segment()
    if seg:
        segments.append(seg)

    # Merge short segments
    segments = merge_short_segments(segments, min_duration)

    # Re-index segments
    for i, seg in enumerate(segments):
        seg.index = i

    return segments


def build_scribe_segments(
    segments: List[dict],
    min_duration: float = 3.0,
    max_duration: float = 15.0,
    episode_id: Optional[int] = None,
) -> List[SmartSegment]:
    """
    Build smart segments from Scribe's sentence-level segments.

    Args:
        segments: List of Scribe segment dicts
        min_duration: Minimum segment duration (3s default)
        max_duration: Maximum segment duration (15s default)
        episode_id: Episode ID to prefix speaker IDs

    Returns:
        List of SmartSegment objects
    """
    if not segments:
        return []

    result: List[SmartSegment] = []
    segment_index = 0

    current_texts: List[str] = []
    current_start: Optional[float] = None
    current_end: Optional[float] = None
    current_speaker: Optional[str] = None
    current_type: str = "speech"

    def finalize_current() -> Optional[SmartSegment]:
        nonlocal segment_index

        if not current_texts or current_start is None or current_end is None:
            return None

        text = " ".join(current_texts).strip()
        text = " ".join(text.split())

        if not text:
            return None

        word_count = len(
            [w for w in text.split() if not w.startswith("<") and not w.startswith("[")]
        )

        seg = SmartSegment(
            index=segment_index,
            start_time=current_start,
            end_time=current_end,
            text=text,
            speaker=current_speaker or "speaker_0",
            word_count=word_count,
            segment_type=current_type,
            confidence=None,
        )
        segment_index += 1
        return seg

    for seg_data in segments:
        seg_type = seg_data.get("type", "speech")
        seg_text = seg_data.get("text", "").strip()
        seg_start = float(seg_data.get("start", 0))
        seg_end = float(seg_data.get("end", 0))
        seg_speaker = normalize_speaker_id(seg_data.get("speaker"), episode_id)

        if not seg_text:
            continue

        if seg_type == "audio_event":
            tag, is_embedded = normalize_audio_event(seg_text)

            if tag and is_embedded:
                if current_texts:
                    current_texts.append(tag)
                    current_end = seg_end
                continue
            else:
                speech_seg = finalize_current()
                if speech_seg:
                    result.append(speech_seg)
                current_texts = []
                current_start = None
                current_end = None
                current_speaker = None

                if tag:
                    result.append(
                        SmartSegment(
                            index=segment_index,
                            start_time=seg_start,
                            end_time=seg_end,
                            text=tag,
                            speaker=seg_speaker,
                            word_count=0,
                            segment_type="audio_event",
                            confidence=None,
                        )
                    )
                    segment_index += 1
                continue

        if current_start is None:
            current_start = seg_start
            current_end = seg_end
            current_speaker = seg_speaker
            current_texts = [seg_text]
            current_type = seg_type
            continue

        potential_duration = seg_end - current_start

        if seg_speaker == current_speaker and potential_duration <= max_duration:
            current_texts.append(seg_text)
            current_end = seg_end
        else:
            speech_seg = finalize_current()
            if speech_seg:
                result.append(speech_seg)

            current_start = seg_start
            current_end = seg_end
            current_speaker = seg_speaker
            current_texts = [seg_text]
            current_type = seg_type

    last_seg = finalize_current()
    if last_seg:
        result.append(last_seg)

    result = merge_short_segments(result, min_duration)

    for i, seg in enumerate(result):
        seg.index = i

    return result


def merge_short_segments(
    segments: List[SmartSegment], min_duration: float = 3.0
) -> List[SmartSegment]:
    """
    Merge segments shorter than min_duration with adjacent segments.
    Prefers merging with same speaker.
    """
    if len(segments) <= 1:
        return segments

    result: List[SmartSegment] = []
    i = 0

    while i < len(segments):
        seg = segments[i]
        duration = seg.end_time - seg.start_time

        if seg.segment_type == "audio_event":
            result.append(seg)
            i += 1
            continue

        if duration >= min_duration:
            result.append(seg)
            i += 1
            continue

        merged = False

        if result and result[-1].segment_type == "speech":
            prev = result[-1]
            prev_duration = prev.end_time - prev.start_time
            combined_duration = prev_duration + duration

            if prev.speaker == seg.speaker and combined_duration <= 20.0:
                prev.end_time = seg.end_time
                prev.text = f"{prev.text} {seg.text}".strip()
                prev.word_count += seg.word_count
                if prev.confidence and seg.confidence:
                    prev.confidence = (prev.confidence + seg.confidence) / 2
                merged = True

        if not merged and i + 1 < len(segments):
            next_seg = segments[i + 1]
            if next_seg.segment_type == "speech" and next_seg.speaker == seg.speaker:
                next_duration = next_seg.end_time - next_seg.start_time
                combined_duration = duration + next_duration

                if combined_duration <= 20.0:
                    segments[i + 1] = SmartSegment(
                        index=next_seg.index,
                        start_time=seg.start_time,
                        end_time=next_seg.end_time,
                        text=f"{seg.text} {next_seg.text}".strip(),
                        speaker=seg.speaker,
                        word_count=seg.word_count + next_seg.word_count,
                        segment_type="speech",
                        confidence=(seg.confidence + next_seg.confidence) / 2
                        if seg.confidence and next_seg.confidence
                        else None,
                    )
                    merged = True

        if not merged:
            result.append(seg)

        i += 1

    return result
