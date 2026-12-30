"""Transcribe a video with local faster-whisper or ElevenLabs Scribe.

Extracts mono 16kHz audio via ffmpeg, runs either local free faster-whisper
(zero API cost, word-level timestamps) or ElevenLabs Scribe (verbatim +
diarize + audio events + word-level timestamps), and writes the Scribe-
compatible response to <edit_dir>/transcripts/<video_stem>.json.

Cached: if the output file already exists, transcription is skipped.

Usage:
    python helpers/transcribe.py <video_path>
    python helpers/transcribe.py <video_path> --backend whisper --language zh
    python helpers/transcribe.py <video_path> --backend elevenlabs --num-speakers 2
    python helpers/transcribe.py <video_path> --edit-dir /custom/edit
"""

from __future__ import annotations

import argparse
import array
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path


SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
DEFAULT_ZH_PROMPT = "以下是普通话口播内容，使用简体中文和标准标点。"
_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def _join_tokens(tokens: list[str]) -> str:
    """Join word/character tokens without inserting spaces adjacent to CJK chars."""
    out = ""
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        if not out:
            out = tok
        elif _is_cjk_char(out[-1]) or _is_cjk_char(tok[0]):
            out += tok
        else:
            out += " " + tok
    return out


def _read_config_value(key: str) -> str:
    for candidate in [Path(__file__).resolve().parent.parent / ".env", Path(".env")]:
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key:
                    return v.strip().strip('"').strip("'")
    return os.environ.get(key, "")


def find_api_key() -> str | None:
    return _read_config_value("ELEVENLABS_API_KEY") or None


def load_api_key() -> str:
    v = find_api_key()
    if not v:
        sys.exit("ELEVENLABS_API_KEY not found in .env or environment")
    return v


def _has_faster_whisper() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def resolve_backend(backend: str = "auto") -> str:
    """Resolve transcription backend: 'whisper' (local free) or 'elevenlabs'."""
    if backend in ("whisper", "elevenlabs"):
        return backend
    if backend != "auto":
        raise ValueError(f"unknown backend '{backend}'")
    env_backend = _read_config_value("TRANSCRIBE_BACKEND").lower()
    if env_backend in ("whisper", "elevenlabs"):
        return env_backend
    if _has_faster_whisper():
        return "whisper"
    if find_api_key():
        return "elevenlabs"
    raise RuntimeError(
        "No transcription backend available. Install local free faster-whisper "
        "(`pip install -e \".[whisper]\"`) or set ELEVENLABS_API_KEY in .env."
    )


def count_audio_tracks(video_path: Path) -> int:
    """How many audio streams the container holds."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    return len([ln for ln in out.stdout.splitlines() if ln.strip()])


def peak_dbfs(wav_path: Path) -> float:
    """Peak level of a 16-bit PCM wav, in dBFS. -inf for digital silence."""
    peak = 0
    with wave.open(str(wav_path), "rb") as w:
        # A chunk at a time: batch mode runs several of these at once, and a two-hour
        # take is 230 MB of 16 kHz mono before the array copy doubles it.
        while frames := w.readframes(1 << 16):
            samples = array.array("h", frames)
            peak = max(peak, max(samples), -min(samples))
    return 20 * math.log10(peak / 32768) if peak > 0 else float("-inf")


def extract_audio(video_path: Path, dest: Path, audio_track: int = 0) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-map", f"0:a:{audio_track}",
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def whisper_segments_to_scribe_payload(segments, language_code: str = "") -> dict:
    """Convert faster-whisper segments with word timestamps to Scribe-compatible JSON."""
    words: list[dict] = []
    word_texts: list[str] = []
    prev_end: float | None = None

    for seg in segments:
        seg_words = getattr(seg, "words", None) or []
        for w in seg_words:
            text = (getattr(w, "word", None) or "").strip()
            if not text:
                continue
            start = round(float(w.start), 3)
            end = round(max(float(w.end), start), 3)
            if prev_end is not None and start > prev_end:
                words.append({
                    "text": " ",
                    "start": prev_end,
                    "end": start,
                    "type": "spacing",
                    "speaker_id": "speaker_0",
                })
            words.append({
                "text": text,
                "start": start,
                "end": end,
                "type": "word",
                "speaker_id": "speaker_0",
            })
            word_texts.append(text)
            prev_end = end

    return {
        "language_code": language_code,
        "text": _join_tokens(word_texts),
        "words": words,
        "backend": "faster-whisper",
    }


def _get_whisper_model(model_size: str, device: str, compute_type: str):
    key = (model_size, device, compute_type)
    if key in _WHISPER_MODEL_CACHE:
        return _WHISPER_MODEL_CACHE[key]
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run `pip install -e \".[whisper]\"` "
            "or `uv sync --extra whisper`, or switch to --backend elevenlabs."
        ) from exc
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    _WHISPER_MODEL_CACHE[key] = model
    return model


def call_whisper(
    audio_path: Path,
    language: str | None = None,
    model_size: str = "small",
    device: str = "auto",
    compute_type: str = "default",
    initial_prompt: str | None = None,
) -> dict:
    """Transcribe locally via faster-whisper with word-level timestamps."""
    model = _get_whisper_model(model_size, device, compute_type)
    if initial_prompt is not None:
        prompt = initial_prompt
    elif language and language.lower().startswith("zh"):
        prompt = DEFAULT_ZH_PROMPT
    else:
        prompt = None

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        condition_on_previous_text=True,
        initial_prompt=prompt,
    )
    detected_lang = getattr(info, "language", "") or (language or "")
    return whisper_segments_to_scribe_payload(list(segments), language_code=detected_lang)


def call_scribe(
    audio_path: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
) -> dict:
    import requests

    data: dict[str, str] = {
        "model_id": "scribe_v1",
        "diarize": "true",
        "tag_audio_events": "true",
        "timestamps_granularity": "word",
    }
    if language:
        data["language_code"] = language
    if num_speakers:
        data["num_speakers"] = str(num_speakers)

    with open(audio_path, "rb") as f:
        resp = requests.post(
            SCRIBE_URL,
            headers={"xi-api-key": api_key},
            files={"file": (audio_path.name, f, "audio/wav")},
            data=data,
            timeout=1800,
        )

    if resp.status_code != 200:
        raise RuntimeError(f"Scribe returned {resp.status_code}: {resp.text[:500]}")

    return resp.json()


def transcript_path(edit_dir: Path, video: Path, audio_track: int = 0) -> Path:
    """Where a video's transcript lands.

    The track belongs in the name, or a rerun with --audio-track hands back the transcript of
    the track it is meant to replace. Track 0 keeps the plain name, so transcripts made before
    the flag existed stay valid. Batch mode tests its cache with this too — one function, so
    the two cannot drift apart.
    """
    suffix = "" if audio_track == 0 else f".track{audio_track}"
    return edit_dir / "transcripts" / f"{video.stem}{suffix}.json"


def transcribe_one(
    video: Path,
    edit_dir: Path,
    api_key: str | None = None,
    language: str | None = None,
    num_speakers: int | None = None,
    verbose: bool = True,
    audio_track: int = 0,
    backend: str = "auto",
    whisper_model: str | None = None,
    whisper_device: str | None = None,
    whisper_compute_type: str | None = None,
    initial_prompt: str | None = None,
) -> Path:
    """Transcribe a single video. Returns path to transcript JSON.

    Cached: returns existing path immediately if the transcript already exists.
    """
    transcripts_dir = edit_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcript_path(edit_dir, video, audio_track)

    if out_path.exists():
        if verbose:
            print(f"cached: {out_path.name}")
        return out_path

    chosen = resolve_backend(backend)

    if verbose:
        print(f"  extracting audio from {video.name}", flush=True)

    n_tracks = count_audio_tracks(video)
    if n_tracks > 1 and verbose:
        print(f"  note: {video.name} has {n_tracks} audio tracks, using track "
              f"{audio_track + 1} (--audio-track to change)", flush=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / f"{video.stem}.wav"
        extract_audio(video, audio, audio_track)

        # Uploading silence costs the same as uploading speech and returns
        # nothing, so catch the wrong-track case before paying for it.
        peak = peak_dbfs(audio)
        if peak < -60.0:
            raise RuntimeError(
                f"track {audio_track + 1} of {video.name} is silent "
                f"(peak {peak:.1f} dBFS) - not transcribing. "
                + (f"The file has {n_tracks} audio tracks; try --audio-track "
                   + " or ".join(str(i) for i in range(n_tracks) if i != audio_track) + "."
                   if n_tracks > 1 else "Check the source audio.")
            )

        size_mb = audio.stat().st_size / (1024 * 1024)
        if chosen == "whisper":
            model_size = whisper_model or _read_config_value("WHISPER_MODEL") or "small"
            device = whisper_device or _read_config_value("WHISPER_DEVICE") or "auto"
            compute_type = whisper_compute_type or _read_config_value("WHISPER_COMPUTE_TYPE") or "default"
            if verbose:
                print(
                    f"  transcribing {video.stem}.wav ({size_mb:.1f} MB) locally "
                    f"with faster-whisper ({model_size}, device={device})",
                    flush=True,
                )
            payload = call_whisper(
                audio,
                language=language,
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                initial_prompt=initial_prompt,
            )
        else:
            key = api_key or load_api_key()
            if verbose:
                print(f"  uploading {video.stem}.wav ({size_mb:.1f} MB)", flush=True)
            payload = call_scribe(audio, key, language, num_speakers)

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    dt = time.time() - t0

    if verbose:
        kb = out_path.stat().st_size / 1024
        print(f"  saved: {out_path.name} ({kb:.1f} KB) in {dt:.1f}s [{chosen}]")
        if isinstance(payload, dict) and "words" in payload:
            print(f"    words: {len(payload['words'])}")

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Transcribe a video with local faster-whisper or ElevenLabs Scribe"
    )
    ap.add_argument("video", type=Path, help="Path to video file")
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=None,
        help="Edit output directory (default: <video_parent>/edit)",
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "whisper", "elevenlabs"),
        default="auto",
        help="Transcription backend. 'auto' prefers local faster-whisper when installed, "
             "else ElevenLabs Scribe.",
    )
    ap.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="faster-whisper model size (default: env WHISPER_MODEL or 'small').",
    )
    ap.add_argument(
        "--whisper-device",
        type=str,
        default=None,
        help="faster-whisper device (default: env WHISPER_DEVICE or 'auto').",
    )
    ap.add_argument(
        "--whisper-compute-type",
        type=str,
        default=None,
        help="faster-whisper compute_type (default: env WHISPER_COMPUTE_TYPE or 'default').",
    )
    ap.add_argument(
        "--initial-prompt",
        type=str,
        default=None,
        help="Optional initial prompt for faster-whisper (defaults to simplified Chinese prompt for --language zh).",
    )
    ap.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional ISO language code (e.g., 'zh', 'en'). Omit to auto-detect.",
    )
    ap.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional number of speakers when known (ElevenLabs Scribe diarization).",
    )
    ap.add_argument(
        "--audio-track",
        type=int,
        default=0,
        help="Zero-based audio track to transcribe. OBS writes the game on track 0 "
             "and the mic on track 1; without this ffmpeg applies its default audio "
             "stream selection, which picks the track with the most channels.",
    )
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    edit_dir = (args.edit_dir or (video.parent / "edit")).resolve()
    chosen = resolve_backend(args.backend)
    api_key = load_api_key() if chosen == "elevenlabs" else None

    transcribe_one(
        video=video,
        edit_dir=edit_dir,
        api_key=api_key,
        language=args.language,
        num_speakers=args.num_speakers,
        audio_track=args.audio_track,
        backend=chosen,
        whisper_model=args.whisper_model,
        whisper_device=args.whisper_device,
        whisper_compute_type=args.whisper_compute_type,
        initial_prompt=args.initial_prompt,
    )


if __name__ == "__main__":
    main()
