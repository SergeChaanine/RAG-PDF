"""Verify speech requests and the spoken-question path through each chat entry point."""

import json
import wave
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
from requests import Response
from streamlit.testing.v1 import AppTest
from test_local_llm_ui import local_environment  # noqa: F401 - shared app fixture

from rag_pdf.config import Settings
from rag_pdf.errors import ProviderError
from rag_pdf.llm import strip_bidi_controls
from rag_pdf.models import Answer
from rag_pdf.speech import SpeechService, spoken_text

ROOT = Path(__file__).resolve().parents[1]


def wav():
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x01" * 7)
    return buffer.getvalue()


def response(content, status=200):
    value = Response()
    value.status_code = status
    value._content = content
    return value


def test_transcription_uploads_wav_and_preserves_input_language(monkeypatch):
    recording = wav()

    def request(url, **options):
        assert url.endswith("/audio/transcriptions")
        assert options["files"]["file"] == ("question.wav", recording, "audio/wav")
        assert options["data"]["model"] == "whisper-large-v3-turbo"
        return response(json.dumps({"text": " العدد ٤١ سنة ٢٠٢٥ "}).encode())

    monkeypatch.setattr("rag_pdf.speech.requests.post", request)
    assert SpeechService("speech-test").transcribe(recording) == "العدد ٤١ سنة ٢٠٢٥"


def test_groq_reads_arabic_and_combines_segments_without_losing_text(monkeypatch):
    answer = "**العدد ٤١** سنة ٢٠٢٥. [Source 1] " + "مرسوم رقم ١٢٠١. " * 45
    chunks = []

    def request(url, **options):
        assert url.endswith("/audio/speech")
        data = options["json"]
        assert data["model"] == "canopylabs/orpheus-arabic-saudi"
        assert 0 < len(data["input"]) <= 200
        chunks.append(data["input"])
        return response(wav())

    monkeypatch.setattr("rag_pdf.speech.requests.post", request)
    audio, format_ = SpeechService("speech-test").synthesize(answer)
    assert format_ == "audio/wav"
    assert len(chunks) > 1 and " ".join(chunks) == spoken_text(answer)
    assert "العدد ٤١ سنة ٢٠٢٥." in chunks[0] and "[Source 1]" not in chunks[0]
    with wave.open(BytesIO(audio), "rb") as stream:
        assert stream.getnframes() == 7 * len(chunks)


@pytest.mark.parametrize(
    "answer,voice_name,spoken",
    [
        ("**Issue 41**. [Source 1]", "en_US-lessac-medium", "Issue 41."),
        ("**العدد ٤١**. [Source 1]", "ar_JO-kareem-medium", "العدد ٤١."),
    ],
)
def test_listen_uses_local_piper_without_a_groq_key(
    monkeypatch, tmp_path, answer, voice_name, spoken,
):
    voices = tmp_path / "piper_voices"
    voices.mkdir()
    model = voices / f"{voice_name}.onnx"
    model.touch()
    model.with_suffix(".onnx.json").touch()

    def load(path):
        assert path == model

        def synthesize(text, stream):
            assert text == spoken
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(22050)
            stream.writeframes(b"\x00\x01" * 7)

        return SimpleNamespace(synthesize_wav=synthesize)

    def unexpected_request(*_args, **_kwargs):
        pytest.fail("Local playback must not send an HTTP request.")

    monkeypatch.setattr("rag_pdf.speech.load_piper_voice", load)
    monkeypatch.setattr("rag_pdf.speech.requests.post", unexpected_request)
    app = AppTest.from_string(
        "from pathlib import Path\n"
        "from rag_pdf.config import Settings\n"
        "from rag_pdf.voice_ui import chat_speech, render_listen\n"
        f"speech = chat_speech(Settings(groq_api_key='', data_dir=Path({str(tmp_path)!r})))\n"
        f"render_listen({answer!r}, speech, section='gazette', scope='gazette', turn=0)\n"
    ).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.get("audio")


def test_missing_piper_voice_shows_setup_instruction(tmp_path):
    with pytest.raises(ProviderError, match=r"python scripts/prepare_piper\.py"):
        SpeechService(groq_key="speech-test", piper_dir=tmp_path).synthesize("English answer.")


def test_azure_reads_escaped_answer_using_lebanese_arabic(monkeypatch):
    def request(url, **options):
        assert url == "https://westeurope.tts.speech.microsoft.com/cognitiveservices/v1"
        assert options["headers"]["Ocp-Apim-Subscription-Key"] == "azure-test"
        voice = next(iter(ElementTree.fromstring(options["data"])))
        assert voice.attrib["name"] == "ar-LB-LaylaNeural"
        assert voice.text == "العدد ٤١ & القرارات"
        return response(b"mp3-content")

    monkeypatch.setattr("rag_pdf.speech.requests.post", request)
    assert SpeechService("speech-test", "azure-test", "westeurope").synthesize(
        "العدد ٤١ & القرارات [Source 2]"
    ) == (b"mp3-content", "audio/mpeg")


@pytest.mark.parametrize("operation,argument", [("transcribe", wav()), ("synthesize", "Answer.")])
def test_speech_failure_has_a_user_readable_message(monkeypatch, operation, argument):
    monkeypatch.setattr("rag_pdf.speech.requests.post", lambda *a, **kw: response(b"error", 429))
    service = SpeechService("speech-test")
    with pytest.raises(ProviderError, match="speech request limit"):
        getattr(service, operation)(argument)


def test_pasted_arabic_keeps_dates_and_drops_direction_overrides():
    script = (
        "import streamlit as st\n"
        "from rag_pdf.speech import SpeechService\n"
        "from rag_pdf.voice_ui import render_chat_input\n"
        "question = render_chat_input('Ask', key='gazette_question', scope='demo', "
        "ready=True, speech=SpeechService())\n"
        "if question: st.write(question)\n"
    )
    app = AppTest.from_string(script, default_timeout=30).run()
    text = "متى صدر العدد ٤١ في 25/09/2025؟"
    app.chat_input[0].set_value("\u202b" + text + "\u202c").run()
    assert not app.exception and app.markdown[0].value == text


@pytest.mark.parametrize("mode", ["document", "prepared_usek", "configured_usek", "gazette"])
def test_spoken_question_and_read_aloud_use_the_existing_chat(
    monkeypatch, local_environment, mode,  # noqa: F811 - pytest fixture name
):
    configured = replace(Settings.from_env(), groq_api_key="speech-test")
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda _: configured))
    recordings, recording_keys = {}, []

    def audio_input(label, *, key):
        recording_keys.append(key)
        return BytesIO(recordings[key]) if key in recordings else None

    monkeypatch.setattr("streamlit.audio_input", audio_input)
    uploaded = [SimpleNamespace(name="program.pdf", getvalue=lambda: b"example")]
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **kw: uploaded)
    transcribed, questions, played = [], [], []
    written_answer = "هذا هو الجواب من المصدر. [Source 1]"

    def transcribe(self, recording):
        transcribed.append(recording)
        return "شو نُشر بالعدد ٤٠؟"

    def answer(**kwargs):
        questions.append(kwargs["question"])
        return Answer(written_answer, kwargs["question"])

    def gazette_answer(self, question, *args, **kwargs):
        return answer(question=question)

    def speak(self, text):
        played.append(text)
        return wav(), "audio/wav"

    monkeypatch.setattr(SpeechService, "transcribe", transcribe)
    monkeypatch.setattr(SpeechService, "synthesize", speak)
    monkeypatch.setattr("rag_pdf.document_ui.answer_question", answer)
    monkeypatch.setattr("rag_pdf.website_ui.answer_question", answer)
    monkeypatch.setattr("rag_pdf.gazette.GazetteChat.answer", gazette_answer)
    entry = {
        "document": "app.py",
        "prepared_usek": "pages/1_USEK_Website.py",
        "configured_usek": "pages/1_USEK_Website.py",
        "gazette": "pages/2_Lebanon_Gazette.py",
    }[mode]
    app = AppTest.from_file(str(ROOT / entry), default_timeout=30).run()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    def record():
        recordings[recording_keys[-1]] = wav()
        app.run()

    def assert_voice_control_follows_chat():
        layout = [
            node.type for node in app.main if node.type in {"chat_message", "popover"}
        ]
        assert layout == ["chat_message"] * len(app.chat_message) + ["popover"]
        assert next(button for button in app.button if button.label == "Transcribe").disabled
        assert not app.text_area

    if mode == "document":
        click("Process all documents")
    if mode == "configured_usek":
        app.checkbox(key="usek_configure_sources").set_value(True).run()
        click("Load crawl snapshot")
        click("Build or reuse website index")

    assert not app.exception and not transcribed and not questions and not played
    record()
    click("Transcribe")
    edited = "شو نُشر بالعدد ٤١ سنة ٢٠٢٥؟"
    assert app.text_area[0].value == "شو نُشر بالعدد ٤٠؟"
    assert not questions
    app.text_area[0].set_value(edited).run()
    click("Send question")
    assert questions == [edited]
    assert len(transcribed) == 1 and not played
    assert any(strip_bidi_controls(item.value) == written_answer for item in app.markdown)
    assert_voice_control_follows_chat()
    click("Listen")
    assert played == [written_answer]
    assert app.get("audio")
    click("Listen")
    assert played == [written_answer] and questions == [edited]

    record()
    click("Transcribe")
    follow_up = "What year was the decree published?"
    app.text_area[0].set_value(follow_up).run()
    click("Send question")
    assert questions == [edited, follow_up]
    assert len(transcribed) == 2 and len(app.chat_message) == 4
    assert_voice_control_follows_chat()
