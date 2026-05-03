import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gen_subtitles


def word(text, start, end):
    return SimpleNamespace(word=text, start=start, end=end)


class SubtitleFormattingTests(unittest.TestCase):
    def test_format_srt_timestamp(self):
        self.assertEqual(gen_subtitles.format_srt_timestamp(-1), "00:00:00,000")
        self.assertEqual(gen_subtitles.format_srt_timestamp(0), "00:00:00,000")
        self.assertEqual(gen_subtitles.format_srt_timestamp(3661.234), "01:01:01,234")

    def test_format_duration(self):
        self.assertEqual(gen_subtitles.format_duration(12.2), "12s")
        self.assertEqual(gen_subtitles.format_duration(65), "1m 5s")
        self.assertEqual(gen_subtitles.format_duration(3665), "1h 1m 5s")

    def test_split_long_subtitle_wraps_without_breaking_words(self):
        text = "one two three four five six seven"
        self.assertEqual(
            gen_subtitles.split_long_subtitle(text, max_chars=12),
            "one two\nthree four\nfive six\nseven",
        )

    def test_words_to_text_handles_whisper_spacing_and_punctuation(self):
        words = [
            word(" Hello", 0.0, 0.2),
            word(" world", 0.3, 0.5),
            word(" !", 0.5, 0.6),
        ]
        self.assertEqual(gen_subtitles.words_to_text(words), "Hello world!")

    def test_ensure_ffmpeg_reports_install_commands(self):
        with patch("gen_subtitles.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Ubuntu/Debian"):
                gen_subtitles.ensure_ffmpeg()


class CueBuildingTests(unittest.TestCase):
    def test_segment_timed_words_filters_empty_and_invalid_words(self):
        segment = SimpleNamespace(
            words=[
                word(" Hello", 0.0, 0.2),
                word(" ", 0.2, 0.3),
                word("bad", 0.4, 0.4),
                word(" world", 0.5, 0.7),
            ]
        )
        self.assertEqual(
            gen_subtitles.segment_timed_words(segment),
            [segment.words[0], segment.words[3]],
        )

    def test_split_word_chunks_splits_on_pause(self):
        words = [
            word(" Hello", 1.0, 1.2),
            word(" there.", 1.3, 1.6),
            word(" Next", 2.8, 3.0),
            word(" line.", 3.1, 3.4),
        ]

        chunks = gen_subtitles.split_word_chunks(
            words,
            max_chars=42,
            max_duration=6.0,
            pause_split=0.75,
        )

        self.assertEqual(chunks, [words[:2], words[2:]])

    def test_build_srt_cues_uses_word_timing_padding(self):
        segment = SimpleNamespace(
            text="Hello there. Next line.",
            start=0.0,
            end=5.0,
            words=[
                word(" Hello", 1.0, 1.2),
                word(" there.", 1.3, 1.6),
                word(" Next", 2.8, 3.0),
                word(" line.", 3.1, 3.4),
            ],
        )

        cues = gen_subtitles.build_srt_cues(
            [segment],
            max_chars=42,
            max_duration=6.0,
            pause_split=0.75,
            timing_padding=0.08,
        )

        self.assertAlmostEqual(cues[0][0], 0.92)
        self.assertAlmostEqual(cues[0][1], 1.68)
        self.assertEqual(cues[0][2], "Hello there.")
        self.assertAlmostEqual(cues[1][0], 2.72)
        self.assertAlmostEqual(cues[1][1], 3.48)
        self.assertEqual(cues[1][2], "Next line.")

    def test_build_srt_cues_trims_overlap(self):
        first = SimpleNamespace(
            text="First.",
            start=0.0,
            end=5.0,
            words=[word(" First.", 1.0, 2.0)],
        )
        second = SimpleNamespace(
            text="Second.",
            start=2.0,
            end=4.0,
            words=[word(" Second.", 2.02, 3.0)],
        )

        cues = gen_subtitles.build_srt_cues(
            [first, second],
            max_chars=42,
            max_duration=6.0,
            pause_split=0.75,
            timing_padding=0.08,
        )

        self.assertLess(cues[0][1], cues[1][0])


if __name__ == "__main__":
    unittest.main()
