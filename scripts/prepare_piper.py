"""Download the two Piper voices and verify local playback."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from wave import open as open_wav

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_pdf.config import Settings  # noqa: E402
from rag_pdf.errors import ProviderError  # noqa: E402
from rag_pdf.speech import PIPER_VOICES, SpeechService, load_piper_voice  # noqa: E402

VOICE_SAMPLES = {
    "English": "Local playback is ready.",
    "Arabic": "أهلاً بكم. التشغيل الصوتي المحلي جاهز.",
}


def sample_duration(folder: Path, sample: str) -> float:
    audio, _ = SpeechService(piper_dir=folder).synthesize(sample)
    with open_wav(BytesIO(audio), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def prepare_voice(folder: Path, voice: str, sample: str) -> float:
    try:
        return sample_duration(folder, sample)
    except ProviderError:
        print(f"Downloading Piper voice {voice}...", flush=True)

    # Piper writes directly to its download path. Keep unfinished files in staging.
    with tempfile.TemporaryDirectory(prefix=".piper-download-", dir=folder) as staging:
        staging_path = Path(staging)
        subprocess.run(
            [sys.executable, "-m", "piper.download_voices", "--data-dir", staging, voice],
            check=True,
            timeout=600,
        )
        duration = sample_duration(staging_path, sample)
        load_piper_voice.cache_clear()
        for suffix in (".onnx", ".onnx.json"):
            filename = voice + suffix
            (staging_path / filename).replace(folder / filename)
        return duration


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--voice-dir", type=Path, default=Settings.from_env().data_dir / "piper_voices"
    )
    args = parser.parse_args()
    if find_spec("piper") is None:
        parser.exit(1, 'Install Piper first with python -m pip install "piper-tts>=1.8,<2".\n')
    folder = args.voice_dir.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)

    for language, voice in PIPER_VOICES.items():
        duration = prepare_voice(folder, voice, VOICE_SAMPLES[language])
        print(f"{language}: verified {duration:.1f} seconds of audio.", flush=True)
    print(f"Piper voices are ready in {folder}")


if __name__ == "__main__":
    main()
