import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


HELPERS_DIR = Path(__file__).parents[1] / "helpers"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HELPERS_DIR / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


grade = _load("custom_grade", "grade.py")
transcribe = _load("custom_transcribe", "transcribe.py")
pack_transcripts = _load("custom_pack_transcripts", "pack_transcripts.py")
render = _load("custom_render", "render.py")


def w(text, start, end, kind="word", speaker_id="speaker_0"):
    return {"type": kind, "text": text, "start": start, "end": end, "speaker_id": speaker_id}


class GradePresetTests(unittest.TestCase):
    def test_mature_mentor_preset_exists(self):
        self.assertIn("mature_mentor", grade.PRESETS)
        preset = grade.get_preset("mature_mentor")
        self.assertIn("eq=", preset)
        self.assertIn("colorbalance=", preset)
        self.assertIn("curves=", preset)


class TranscribeBackendTests(unittest.TestCase):
    def test_whisper_segments_to_scribe_payload(self):
        segments = [
            SimpleNamespace(
                words=[
                    SimpleNamespace(word="男", start=0.1012, end=0.2504),
                    SimpleNamespace(word="人", start=0.2504, end=0.4008),
                    SimpleNamespace(word="成", start=0.9001, end=1.0509),
                    SimpleNamespace(word="长", start=1.0509, end=1.2002),
                ]
            ),
            SimpleNamespace(
                words=[
                    SimpleNamespace(word="IP", start=1.300, end=1.600),
                    SimpleNamespace(word="。", start=1.600, end=1.650),
                ]
            ),
        ]
        payload = transcribe.whisper_segments_to_scribe_payload(segments, language_code="zh")
        self.assertEqual(payload["backend"], "faster-whisper")
        self.assertEqual(payload["language_code"], "zh")
        self.assertEqual(payload["text"], "男人成长IP。")
        types = [item["type"] for item in payload["words"]]
        self.assertIn("spacing", types)
        self.assertEqual(types.count("word"), 6)
        first_word = payload["words"][0]
        self.assertEqual(first_word["start"], 0.101)
        self.assertEqual(first_word["end"], 0.25)
        self.assertEqual(first_word["speaker_id"], "speaker_0")
        spacing = [item for item in payload["words"] if item["type"] == "spacing"][0]
        self.assertEqual(spacing["start"], 0.401)
        self.assertEqual(spacing["end"], 0.9)

    def test_resolve_backend_prefers_whisper(self):
        with (
            patch.object(transcribe, "_read_config_value", return_value=""),
            patch.object(transcribe, "_has_faster_whisper", return_value=True),
            patch.object(transcribe, "find_api_key", return_value="sk-test"),
        ):
            self.assertEqual(transcribe.resolve_backend("auto"), "whisper")

    def test_resolve_backend_falls_back_to_elevenlabs(self):
        with (
            patch.object(transcribe, "_read_config_value", return_value=""),
            patch.object(transcribe, "_has_faster_whisper", return_value=False),
            patch.object(transcribe, "find_api_key", return_value="sk-test"),
        ):
            self.assertEqual(transcribe.resolve_backend("auto"), "elevenlabs")

    def test_resolve_backend_honors_env_override(self):
        with (
            patch.object(transcribe, "_read_config_value", return_value="elevenlabs"),
            patch.object(transcribe, "_has_faster_whisper", return_value=True),
        ):
            self.assertEqual(transcribe.resolve_backend("auto"), "elevenlabs")

    def test_resolve_backend_errors_when_none_available(self):
        with (
            patch.object(transcribe, "_read_config_value", return_value=""),
            patch.object(transcribe, "_has_faster_whisper", return_value=False),
            patch.object(transcribe, "find_api_key", return_value=None),
        ):
            with self.assertRaises(RuntimeError):
                transcribe.resolve_backend("auto")


class PackTranscriptsCjkTests(unittest.TestCase):
    def test_joins_cjk_without_spaces_and_keeps_ascii_spaces(self):
        words = [
            w("真", 0.0, 0.2),
            w("正", 0.2, 0.4),
            w("的", 0.4, 0.5),
            w("高", 0.5, 0.7),
            w("价", 0.7, 0.9),
            w("值", 0.9, 1.1),
            w("IP", 1.1, 1.3),
            w("man", 1.3, 1.5),
            w("power", 1.5, 1.7),
            w(" ", 1.7, 2.4, kind="spacing"),
            w("别", 2.4, 2.6),
            w("讨", 2.6, 2.8),
            w("好", 2.8, 3.0),
        ]
        phrases = pack_transcripts.group_into_phrases(words, silence_threshold=0.5)
        self.assertEqual(len(phrases), 2)
        self.assertEqual(phrases[0]["text"], "真正的高价值IP man power")
        self.assertEqual(phrases[1]["text"], "别讨好")


class ChineseCaptionsTests(unittest.TestCase):
    def test_chunk_words_cjk_breaks_on_punct_pause_and_max_chars(self):
        zh_words = [
            w("你", 0.0, 0.1), w("真", 0.1, 0.2), w("以", 0.2, 0.3), w("为", 0.3, 0.4),
            w("她", 0.4, 0.5), w("看", 0.5, 0.6), w("重", 0.6, 0.7), w("的", 0.7, 0.8),
            w("是", 0.8, 0.9), w("你", 0.9, 1.0), w("好", 1.0, 1.1), w("？", 1.1, 1.2),
            w("别", 1.3, 1.4), w("傻", 1.4, 1.5), w("了", 1.5, 1.6), w("，", 1.6, 1.7),
            w("她", 1.75, 1.85), w("看", 1.85, 1.95), w("重", 1.95, 2.05), w("的", 2.05, 2.15),
            w("是", 2.15, 2.25), w("价", 2.25, 2.35), w("值", 2.35, 2.45), w("，", 2.45, 2.55),
            w("懂", 2.6, 2.7), w("吗", 2.7, 2.8), w("？", 2.8, 2.9),
            w("第", 3.4, 3.5), w("一", 3.5, 3.6), w("点", 3.6, 3.7), w("很", 3.7, 3.8),
            w("现", 3.8, 3.9), w("实", 3.9, 4.0), w("。", 4.0, 4.1),
        ]
        chunks = render.chunk_words(zh_words)
        joined = [render.join_tokens([x["text"] for x in c]) for c in chunks]
        self.assertEqual(joined[0], "你真以为她看重的是你好？")
        self.assertEqual(joined[1], "别傻了，她看重的是价值，")
        self.assertEqual(joined[2], "懂吗？")
        self.assertEqual(joined[3], "第一点很现实。")
        # Verify hard cap of 12 chars on unpunctuated long runs
        long_run = [w(ch, i * 0.1, i * 0.1 + 0.08) for i, ch in enumerate("这是一段没有任何标点的超长口播内容")]
        long_chunks = [render.join_tokens([x["text"] for x in c]) for c in render.chunk_words(long_run)]
        self.assertTrue(all(len(s) <= render.CJK_MAX_CHARS for s in long_chunks))
        self.assertEqual("".join(long_chunks), "这是一段没有任何标点的超长口播内容")

        # Pause >= 0.3s splits even without punctuation
        pause_words = [w("记", 0.0, 0.1), w("住", 0.1, 0.2), w("自", 0.6, 0.7), w("律", 0.7, 0.8)]
        pause_chunks = [render.join_tokens([x["text"] for x in c]) for c in render.chunk_words(pause_words)]
        self.assertEqual(pause_chunks, ["记住", "自律"])

    def test_build_master_srt_chinese_and_highlights(self):
        words = [
            w("做", 0.1, 0.2), w("自", 0.2, 0.3), w("己", 0.3, 0.4), w("的", 0.4, 0.5),
            w("IP", 0.5, 0.7), w("，", 0.7, 0.75),
            w("别", 0.8, 0.9), w("再", 0.9, 1.0), w("低", 1.0, 1.1), w("声", 1.1, 1.2),
            w("下", 1.2, 1.3), w("气", 1.3, 1.4), w("。", 1.4, 1.45),
            w("明", 1.9, 2.0), w("白", 2.0, 2.1), w("吗", 2.1, 2.2), w("？", 2.2, 2.25),
            w("必", 2.7, 2.8), w("须", 2.8, 2.9), w("清", 2.9, 3.0), w("醒", 3.0, 3.1),
            w("！", 3.1, 3.15),
        ]
        with tempfile.TemporaryDirectory() as d:
            edit = Path(d)
            (edit / "transcripts").mkdir()
            (edit / "transcripts" / "clip1.json").write_text(
                json.dumps({"words": words}, ensure_ascii=False), encoding="utf-8"
            )
            edl_plain = {
                "sources": {"clip1": "clip1.mp4"},
                "ranges": [{"source": "clip1", "start": 0.0, "end": 3.5}],
            }
            out_plain = edit / "plain.srt"
            render.build_master_srt(edl_plain, edit, out_plain)
            cues_plain = [b.splitlines()[2] for b in out_plain.read_text(encoding="utf-8").strip().split("\n\n")]
            self.assertEqual(cues_plain, ["做自己的IP", "别再低声下气", "明白吗？", "必须清醒！"])

            edl_hl = {
                **edl_plain,
                "subtitle_highlights": ["IP", "清醒", "必须清醒"],
            }
            out_hl = edit / "hl.srt"
            render.build_master_srt(edl_hl, edit, out_hl)
            cues_hl = [b.splitlines()[2] for b in out_hl.read_text(encoding="utf-8").strip().split("\n\n")]
            self.assertEqual(
                cues_hl,
                [
                    '做自己的<font color="#E5C07B">IP</font>',
                    "别再低声下气",
                    "明白吗？",
                    '<font color="#E5C07B">必须清醒</font>！',
                ],
            )

    def test_resolve_subtitle_style_auto_override_and_raw(self):
        with tempfile.TemporaryDirectory() as d:
            zh_srt = Path(d) / "zh.srt"
            en_srt = Path(d) / "en.srt"
            zh_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n男人要清醒\n", encoding="utf-8")
            en_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nSTAY SHARP\n", encoding="utf-8")

            zh_style = render.resolve_subtitle_style("auto", zh_srt)
            self.assertIn(f"FontName={render.default_cjk_font()}", zh_style)
            self.assertIn("MarginV=88", zh_style)

            en_style = render.resolve_subtitle_style("auto", en_srt)
            self.assertEqual(en_style, render.SUB_FORCE_STYLE)

            overridden = render.resolve_subtitle_style("zh-mentor", zh_srt, font_override="Source Han Sans SC")
            self.assertIn("FontName=Source Han Sans SC", overridden)

            raw = "FontSize=20,PrimaryColour=&H00FFFFFF"
            self.assertEqual(render.resolve_subtitle_style(raw, zh_srt), raw)
            raw_with_font = render.resolve_subtitle_style(raw, zh_srt, font_override="CustomFont")
            self.assertTrue(raw_with_font.startswith("FontName=CustomFont,"))

    def test_escape_ffmpeg_filter_path(self):
        p = Path("/tmp/test'dir/sub.srt")
        escaped = render._escape_ffmpeg_filter_path(p)
        self.assertNotIn("'", escaped.replace(r"\'", ""))
        self.assertIn(r"\'", escaped)
        if sys.platform == "win32":
            self.assertIn(r"\:", escaped)
            self.assertNotIn("\\", escaped.replace(r"\:", "").replace(r"\'", ""))


if __name__ == "__main__":
    unittest.main()
