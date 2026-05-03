# local_subtitles

Small local CLI for creating readable `.srt` subtitles from video files with
`ffmpeg` and `faster-whisper`.

It is intentionally minimal: one video in, one `.srt` out. The defaults are
CPU-friendly, and subtitle cues are built from word timestamps so they line up
more closely with speech instead of staying on screen through long silences.

## Requirements

- Python 3.10+
- `ffmpeg`
- Python dependencies from `requirements.txt`

Install `ffmpeg` with your system package manager:

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
winget install Gyan.FFmpeg
```

Then install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The first run may download the selected Whisper model.

## Usage

```bash
python3 gen_subtitles.py --input video.mp4
```

By default, the output is written next to the input video with the same base
name and an `.srt` extension:

```text
video.mp4 -> video.srt
```

You can choose a different output path:

```bash
python3 gen_subtitles.py --input video.mkv --output subtitles.srt
```

Common options:

```bash
# Faster draft
python3 gen_subtitles.py --input video.mp4 --model small

# Better accuracy, slower on CPU
python3 gen_subtitles.py --input video.mp4 --model large-v3-turbo

# Tell Whisper the language instead of auto-detecting
python3 gen_subtitles.py --input video.mp4 --language en

# Translate speech to English subtitles
python3 gen_subtitles.py --input video.mp4 --task translate

# NVIDIA GPU
python3 gen_subtitles.py --input video.mp4 --device cuda --compute-type float16
```

See all options and defaults:

```bash
python3 gen_subtitles.py --help
```

## Subtitle timing controls

The script uses word timestamps by default. These options help tune how long
subtitles stay on screen:

```bash
--pause-split 0.75     # split cues after this much silence between words
--timing-padding 0.08  # small padding around first/last spoken word
--max-duration 6.0     # maximum cue duration when word timings are available
--max-chars 42         # approximate max characters per subtitle line
```

If subtitles linger too long during silence, try:

```bash
python3 gen_subtitles.py --input video.mp4 --pause-split 0.5 --timing-padding 0
```

## Install as a command

Optional editable install:

```bash
python3 -m pip install -e .
```

Then run:

```bash
gen-subtitles --input video.mp4
```

## Tests

The tests cover the pure subtitle formatting and cue-splitting logic:

```bash
python3 -m unittest
```

## License

MIT
