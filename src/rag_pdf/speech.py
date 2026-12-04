"""Speech adapters for spoken questions and local or cloud answer playback."""

from __future__ import annotations

import re
import wave
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import requests

from rag_pdf.errors import ProviderError
from rag_pdf.llm import _answer_language

GROQ_AUDIO = "https://api.groq.com/openai/v1/audio"
MAX_RECORDING_BYTES = 2_000_000  # About one minute of 16 kHz mono WAV.
ORPHEUS_LIMIT = 200
REQUEST_TIMEOUT = (5, 30)
PIPER_VOICES = {"English": "en_US-lessac-medium", "Arabic": "ar_JO-kareem-medium"}


@dataclass(frozen=True)
class SpeechService:
    groq_key: str = field(default="", repr=False)
    azure_key: str = field(default="", repr=False)
    azure_region: str = ""
    piper_dir: Path | None = None

    @property
    def playback_provider(self) -> str:
        if self.azure_key and self.azure_region:
            return "Azure Speech"
        if self.piper_dir is not None:
            return "Piper"
        return "Groq" if self.groq_key else ""

    def transcribe(self, recording: bytes) -> str:
        """Preserve the spoken language for the existing bilingual chat flow."""
        if not recording or len(recording) > MAX_RECORDING_BYTES:
            raise ProviderError("Record a question under one minute and try again.")
        response = self._groq(
            "transcriptions",
            files={"file": ("question.wav", recording, "audio/wav")},
            data={
                "model": "whisper-large-v3-turbo",
                "response_format": "json",
                "temperature": "0",
            },
        )
        try:
            transcript = response.json()["text"].strip()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("Groq returned an invalid transcript.") from exc
        if not transcript:
            raise ProviderError("No speech was detected. Try recording again.")
        return transcript

    def synthesize(self, answer: str) -> tuple[bytes, str]:
        """Speak the visible answer and return one playable audio file."""
        text = spoken_text(answer)
        if not text:
            raise ProviderError("This answer has no text to read aloud.")
        language = _answer_language(answer) or "English"
        arabic = language == "Arabic"
        if self.playback_provider == "Azure Speech":
            return self._azure_speech(text, arabic), "audio/mpeg"
        if self.piper_dir is not None:
            path = self.piper_dir / f"{PIPER_VOICES[language]}.onnx"
            return synthesize_piper(text, path), "audio/wav"
        model = "canopylabs/orpheus-arabic-saudi" if arabic else "canopylabs/orpheus-v1-english"
        voice = "noura" if arabic else "troy"
        clips = (
            self._groq(
                "speech",
                json={"model": model, "voice": voice, "input": segment, "response_format": "wav"},
            ).content
            for segment in speech_segments(text)
        )
        return join_wav(clips), "audio/wav"

    def _groq(self, endpoint: str, **payload) -> requests.Response:
        if not self.groq_key:
            raise ProviderError("Set GROQ_API_KEY to use Groq speech.")
        return speech_request(
            "Groq", f"{GROQ_AUDIO}/{endpoint}",
            headers={"Authorization": f"Bearer {self.groq_key}"}, **payload,
        )

    def _azure_speech(self, text: str, arabic: bool) -> bytes:
        if not re.fullmatch(r"[a-z0-9]+", self.azure_region):
            raise ProviderError("Set AZURE_SPEECH_REGION to your Speech resource region.")
        language = "ar-LB" if arabic else "en-US"
        voice = "ar-LB-LaylaNeural" if arabic else "en-US-JennyNeural"
        ssml = (
            f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            f'xml:lang="{language}"><voice name="{voice}">{escape(text)}</voice></speak>'
        )
        return speech_request(
            "Azure Speech",
            f"https://{self.azure_region}.tts.speech.microsoft.com/cognitiveservices/v1",
            headers={
                "Ocp-Apim-Subscription-Key": self.azure_key,
                "Content-Type": "application/ssml+xml",
                "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
                "User-Agent": "RAG-PDF",
            },
            data=ssml.encode("utf-8"),
        ).content


@lru_cache(maxsize=2)
def load_piper_voice(path: Path):
    from piper import PiperVoice

    return PiperVoice.load(path)


def synthesize_piper(text: str, path: Path) -> bytes:
    if not path.is_file() or not path.with_suffix(".onnx.json").is_file():
        raise ProviderError(
            f"Piper voice {path.stem} is missing. Run python scripts/prepare_piper.py."
        )
    audio = BytesIO()
    try:
        voice = load_piper_voice(path)
        with wave.open(audio, "wb") as wav:
            voice.synthesize_wav(text, wav)
            frames = wav.getnframes()
    except ImportError as exc:
        raise ProviderError("Install piper-tts to enable local playback.") from exc
    except Exception as exc:
        # Native ONNX and phonemizer failures use dependency-specific exception types.
        raise ProviderError(
            f"Piper could not read this answer using {path.stem}. "
            "Run python scripts/prepare_piper.py to check the voice."
        ) from exc
    if not frames:
        raise ProviderError("Piper produced no audio for this answer.")
    return audio.getvalue()


def speech_request(provider: str, url: str, **kwargs) -> requests.Response:
    try:
        response = requests.post(url, timeout=REQUEST_TIMEOUT, allow_redirects=False, **kwargs)
    except requests.RequestException as exc:
        raise ProviderError(f"Could not reach {provider}. Check your connection.") from exc
    if response.status_code in {401, 403}:
        raise ProviderError(f"{provider} denied the speech request. Check your key and access.")
    if response.status_code == 429:
        raise ProviderError(f"{provider} has reached its speech request limit. Try again shortly.")
    if response.status_code != 200 or not response.content:
        raise ProviderError(f"{provider} could not process this speech request. Please retry.")
    return response


def spoken_text(answer: str) -> str:
    """Keep the answer's words, dates and numbers while removing visual markup."""
    text = re.sub(
        r"\[(?:source|المصدر|مصدر)\s*\d+[^\]\n]*\](?:\(https?://[^\s)]+\))?",
        "",
        answer,
        flags=re.I,
    )
    text = re.sub(r"\[([^\]\n]+)\]\(https?://[^\s)]+\)", r"\1", text)
    text = re.sub(r"<https?://[^>]+>|https?://[^\s<>]+", "", text)
    text = re.sub(r"(?m)^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}\s+|[-*+]\s+|>\s*|~~~[^\n]*|\x60{3}[^\n]*)", "", text)
    text = text.replace("**", "").replace("__", "").replace("\x60", "")
    lines = [re.sub(r"\s*\|\s*", ", ", line.strip().strip("|")) for line in text.splitlines()]
    return " ".join(" ".join(lines).split())


def speech_segments(text: str) -> Iterator[str]:
    """Split at sentence or word boundaries for Groq's per-request limit."""
    while len(text) > ORPHEUS_LIMIT:
        window = text[:ORPHEUS_LIMIT + 1]
        boundaries = list(re.finditer(r"[.!?؟؛](?=\s)", window))
        split = boundaries[-1].end() if boundaries else window.rfind(" ")
        split = split if split > 0 else ORPHEUS_LIMIT
        yield text[:split].strip()
        text = text[split:].lstrip()
    if text:
        yield text


def join_wav(clips: Iterable[bytes]) -> bytes:
    """Combine whole PCM frames and write a single correct WAV header."""
    result = BytesIO()
    clips = iter(clips)
    first = next(clips, b"")
    try:
        with wave.open(BytesIO(first), "rb") as initial, wave.open(result, "wb") as output:
            output.setparams(initial.getparams())
            output.writeframesraw(initial.readframes(initial.getnframes()))
            for clip in clips:
                with wave.open(BytesIO(clip), "rb") as part:
                    if output.getparams()[:3] != part.getparams()[:3]:
                        raise wave.Error("Mismatched speech audio format")
                    output.writeframesraw(part.readframes(part.getnframes()))
    except (wave.Error, EOFError) as exc:
        raise ProviderError("Groq returned audio that could not be played. Try again.") from exc
    return result.getvalue()
