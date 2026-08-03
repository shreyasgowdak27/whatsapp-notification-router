"""
Media handling for image posters/screenshots and voice notes.

Images: base64-encoded and sent straight to Claude's vision input so the
model can OCR text and read visual intent (sale poster vs. official notice
vs. phishing screenshot) in one pass.

Voice notes: transcribed locally with faster-whisper (CPU, small model)
since the Anthropic API does not accept raw audio input. Transcription is
cached to disk so re-runs don't re-transcribe.
"""
from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

from . import config

_whisper_model = None  # lazy-loaded singleton


def encode_image_b64(path: str) -> tuple[str, str] | None:
    p = Path(path)
    if not p.exists():
        return None
    media_type = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    data = base64.standard_b64encode(p.read_bytes()).decode("utf-8")
    return data, media_type


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel(config.WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    return _whisper_model


def transcribe_voice_note(path: str) -> str:
    """Transcribe a voice note to text, with disk caching. Returns an
    empty-ish placeholder string (never raises) if ASR is unavailable so
    the pipeline can still run using metadata-only reasoning."""
    p = Path(path)
    if not p.exists():
        return "[voice note file not found]"

    cache_file = config.CACHE_DIR / f"asr_{p.stem}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())["text"]

    try:
        model = _get_whisper_model()
        segments, _info = model.transcribe(str(p), beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if not text:
            text = "[voice note: no speech detected / unclear audio]"
    except Exception as exc:  # pragma: no cover - defensive, keeps pipeline alive
        text = f"[voice note transcription unavailable: {exc.__class__.__name__}]"

    cache_file.write_text(json.dumps({"text": text}))
    return text
