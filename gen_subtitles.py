#!/usr/bin/env python3

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path


FFMPEG_INSTALL_HELP = """ffmpeg was not found. Install ffmpeg and try again.

Ubuntu/Debian: sudo apt install ffmpeg
macOS: brew install ffmpeg
Windows: winget install Gyan.FFmpeg"""

DEFAULT_MODEL = "medium"
DEFAULT_DEVICE = "cpu"
DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_CPU_THREADS = min(os.cpu_count() or 1, 6)
DEFAULT_BEAM_SIZE = 1
DEFAULT_MAX_CHARS = 42
DEFAULT_MAX_DURATION = 6.0
DEFAULT_PAUSE_SPLIT = 0.75
DEFAULT_TIMING_PADDING = 0.08
DEFAULT_LANGUAGE = "auto"
DEFAULT_VAD = True


def format_duration(seconds: float) -> str:
    """
    Format elapsed wall-clock time for logs.
    """
    seconds = max(0, round(seconds))

    hours = seconds // 3600
    seconds %= 3600

    minutes = seconds // 60
    seconds %= 60

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    if minutes:
        return f"{minutes}m {seconds}s"

    return f"{seconds}s"


class DefaultsHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """
    Show useful defaults without printing None for dynamic defaults.
    """

    def _get_help_string(self, action: argparse.Action) -> str:
        help_text = action.help or ""

        if "%(default)" in help_text:
            return help_text

        default_label = getattr(action, "default_label", None)

        if default_label is not None:
            return f"{help_text} (default: {default_label})"

        if action.option_strings and action.default is not None:
            if action.default != argparse.SUPPRESS:
                return f"{help_text} (default: %(default)s)"

        return help_text


def positive_int(value: str) -> int:
    """
    argparse type for settings that must be 1 or higher.
    """
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return number


def positive_float(value: str) -> float:
    """
    argparse type for settings that must be greater than 0.
    """
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc

    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")

    return number


def non_negative_float(value: str) -> float:
    """
    argparse type for settings that must be 0 or higher.
    """
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc

    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or higher")

    return number


def ensure_ffmpeg() -> None:
    """
    Fail early with install hints if ffmpeg is not available.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(FFMPEG_INSTALL_HELP)


def extract_audio(input_video: Path, output_wav: Path) -> None:
    """
    Extract audio from video as 16 kHz mono WAV, which is ideal for Whisper.
    """
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        "-i", str(input_video),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-acodec", "pcm_s16le",
        str(output_wav),
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(FFMPEG_INSTALL_HELP) from exc

    if result.returncode != 0:
        stderr = result.stderr.strip() or "Unknown ffmpeg error."
        raise RuntimeError(f"Could not extract audio from {input_video}:\n{stderr}")


def format_srt_timestamp(seconds: float) -> str:
    """
    Convert seconds to SRT timestamp: HH:MM:SS,mmm
    """
    if seconds < 0:
        seconds = 0

    milliseconds = round(seconds * 1000)

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    secs = milliseconds // 1000
    millis = milliseconds % 1000

    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def clean_text(text: str) -> str:
    """
    Clean subtitle text lightly without changing meaning.
    """
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def split_long_subtitle(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """
    Wrap subtitle text into readable lines.
    """
    text = clean_text(text)

    lines = textwrap.wrap(
        text,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )

    return "\n".join(lines) if lines else text


def words_to_text(words) -> str:
    """
    Join faster-whisper word timestamp entries back into readable text.
    """
    raw_words = [word.word for word in words]

    if any(raw_word.startswith(" ") for raw_word in raw_words):
        text = "".join(raw_words)
    else:
        text = " ".join(raw_words)

    text = clean_text(text)
    text = re.sub(r"\s+([,.;:!?…])", r"\1", text)
    text = re.sub(r"([¿¡])\s+", r"\1", text)
    return text


def segment_timed_words(segment) -> list:
    """
    Return usable word timestamp entries from a faster-whisper segment.
    """
    words = []

    for word in getattr(segment, "words", None) or []:
        text = clean_text(word.word)

        if not text:
            continue

        if word.start is None or word.end is None:
            continue

        if word.end <= word.start:
            continue

        words.append(word)

    return words


def split_word_chunks(
    words: list,
    max_chars: int,
    max_duration: float,
    pause_split: float,
) -> list[list]:
    """
    Split a transcribed segment into subtitle-sized chunks using word timings.
    """
    chunks = []
    current_words = []
    max_cue_chars = max_chars * 2

    for word in words:
        if current_words:
            pause = word.start - current_words[-1].end
            duration = word.end - current_words[0].start
            current_text = words_to_text(current_words)
            next_text = words_to_text([*current_words, word])
            sentence_complete = current_text.endswith((".", "?", "!", "…"))

            should_split = (
                pause >= pause_split
                or duration > max_duration
                or len(next_text) > max_cue_chars
                or (sentence_complete and len(current_text) >= max_chars)
            )

            if should_split:
                chunks.append(current_words)
                current_words = []

        current_words.append(word)

    if current_words:
        chunks.append(current_words)

    return chunks


def build_srt_cues(
    segments,
    max_chars: int,
    max_duration: float,
    pause_split: float,
    timing_padding: float,
) -> list[list]:
    """
    Convert faster-whisper segments to [start, end, text] subtitle cues.
    """
    cues = []

    for segment in segments:
        words = segment_timed_words(segment)

        if words:
            chunks = split_word_chunks(
                words,
                max_chars=max_chars,
                max_duration=max_duration,
                pause_split=pause_split,
            )

            for chunk in chunks:
                text = words_to_text(chunk)

                if not text:
                    continue

                start = max(0.0, chunk[0].start - timing_padding)
                end = chunk[-1].end + timing_padding
                cues.append([start, end, split_long_subtitle(text, max_chars=max_chars)])

            continue

        text = clean_text(segment.text)

        if not text:
            continue

        cues.append([
            max(0.0, segment.start),
            segment.end,
            split_long_subtitle(text, max_chars=max_chars),
        ])

    cues.sort(key=lambda cue: (cue[0], cue[1]))

    for index, cue in enumerate(cues[:-1]):
        next_start = cues[index + 1][0]
        max_end = next_start - 0.01

        if cue[1] > max_end and max_end > cue[0]:
            cue[1] = max_end

    return cues


def write_srt(
    segments,
    output_srt: Path,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_duration: float = DEFAULT_MAX_DURATION,
    pause_split: float = DEFAULT_PAUSE_SPLIT,
    timing_padding: float = DEFAULT_TIMING_PADDING,
) -> None:
    """
    Write faster-whisper segments to a valid .srt file.
    """
    cues = build_srt_cues(
        segments,
        max_chars=max_chars,
        max_duration=max_duration,
        pause_split=pause_split,
        timing_padding=timing_padding,
    )

    with output_srt.open("w", encoding="utf-8") as f:
        subtitle_index = 1

        for cue in cues:
            start_seconds, end_seconds, text = cue

            # Avoid zero-length subtitles.
            if end_seconds <= start_seconds:
                continue

            start = format_srt_timestamp(start_seconds)
            end = format_srt_timestamp(end_seconds)

            f.write(f"{subtitle_index}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")

            subtitle_index += 1


def transcribe_to_srt(
    input_video: Path,
    output_srt: Path,
    model_size: str,
    device: str,
    compute_type: str,
    language: str | None,
    task: str,
    vad_filter: bool,
    beam_size: int,
    cpu_threads: int,
    max_chars: int,
    max_duration: float,
    pause_split: float,
    timing_padding: float,
) -> None:
    start_time = time.monotonic()
    ensure_ffmpeg()

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = Path(temp_dir) / "audio.wav"

        print("Extracting audio...")
        extract_audio(input_video, audio_path)

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install dependencies with "
                "`pip install -r requirements.txt` and try again."
            ) from exc

        print(
            f"Loading faster-whisper model: {model_size} "
            f"({device}, {compute_type}, {cpu_threads} CPU threads)"
        )
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )

        print("Transcribing...")
        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            task=task,
            beam_size=beam_size,
            best_of=1,
            vad_filter=vad_filter,
            word_timestamps=True,
            condition_on_previous_text=True,
            temperature=0.0,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            hallucination_silence_threshold=1.0,
        )

        print(
            f"Detected language: {info.language} "
            f"with probability {info.language_probability:.2f}"
        )

        # Important: segments is a generator, so write while consuming it.
        write_srt(
            segments,
            output_srt,
            max_chars=max_chars,
            max_duration=max_duration,
            pause_split=pause_split,
            timing_padding=timing_padding,
        )

        print(f"Done: {output_srt}")
        print(f"Elapsed time: {format_duration(time.monotonic() - start_time)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an .srt subtitle file from a video file using faster-whisper.",
        epilog="""examples:
  python3 gen_subtitles.py --input video.mp4
  python3 gen_subtitles.py --input video.mkv --output subtitles.srt
  python3 gen_subtitles.py --input video.mp4 --model small
""",
        formatter_class=DefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        required=True,
        metavar="VIDEO",
        help="Input video file. Required; any format ffmpeg can read.",
    )
    output_action = parser.add_argument(
        "--output",
        metavar="SRT",
        help="Output .srt file.",
    )
    output_action.default_label = "input file name with .srt in the same folder"
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Model size/name. medium balances quality and CPU speed. Use small "
            "for faster drafts or large-v3-turbo for better accuracy if you can wait."
        ),
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        choices=["auto", "cuda", "cpu"],
        help="Use cpu by default. Use cuda for an NVIDIA GPU, or auto to let faster-whisper choose.",
    )
    parser.add_argument(
        "--compute-type",
        default=DEFAULT_COMPUTE_TYPE,
        help="Default int8 is fastest/safest on CPU. Use float16 on CUDA GPUs.",
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="Language code, e.g. en, es, fr, pt, or auto for detection.",
    )
    parser.add_argument(
        "--task",
        default="transcribe",
        choices=["transcribe", "translate"],
        help="transcribe keeps original language; translate outputs English.",
    )
    parser.add_argument(
        "--vad",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_VAD,
        help="Use voice activity detection to skip silence and reduce hallucinations.",
    )
    parser.add_argument(
        "--beam-size",
        type=positive_int,
        default=DEFAULT_BEAM_SIZE,
        help="Default 1 keeps CPU transcription responsive. Higher can improve accuracy but is slower.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=positive_int,
        default=DEFAULT_CPU_THREADS,
        help="CPU threads for faster-whisper.",
    )
    parser.add_argument(
        "--max-chars",
        type=positive_int,
        default=DEFAULT_MAX_CHARS,
        help="Approximate max characters per subtitle line before wrapping.",
    )
    parser.add_argument(
        "--max-duration",
        type=positive_float,
        default=DEFAULT_MAX_DURATION,
        help="Maximum seconds per subtitle cue when word timings are available.",
    )
    parser.add_argument(
        "--pause-split",
        type=positive_float,
        default=DEFAULT_PAUSE_SPLIT,
        help="Start a new subtitle cue after this many seconds of silence between words.",
    )
    parser.add_argument(
        "--timing-padding",
        type=non_negative_float,
        default=DEFAULT_TIMING_PADDING,
        help="Seconds to pad around the first and last spoken word in each cue.",
    )

    args = parser.parse_args()

    input_video = Path(args.input).expanduser().resolve()

    if not input_video.exists():
        raise FileNotFoundError(f"Input file not found: {input_video}")

    if not input_video.is_file():
        raise ValueError(f"Input path is not a file: {input_video}")

    if args.output:
        output_srt = Path(args.output).expanduser().resolve()
    else:
        output_srt = input_video.with_suffix(".srt")

    if output_srt == input_video:
        raise ValueError("Output path is the same as the input file; refusing to overwrite it.")

    if not output_srt.parent.exists():
        raise FileNotFoundError(f"Output folder not found: {output_srt.parent}")

    language = args.language.strip()
    language = None if not language or language.lower() == "auto" else language

    transcribe_to_srt(
        input_video=input_video,
        output_srt=output_srt,
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=language,
        task=args.task,
        vad_filter=args.vad,
        beam_size=args.beam_size,
        cpu_threads=args.cpu_threads,
        max_chars=args.max_chars,
        max_duration=args.max_duration,
        pause_split=args.pause_split,
        timing_padding=args.timing_padding,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
