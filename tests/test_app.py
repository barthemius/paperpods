from pathlib import Path

import pytest

from paperpods.app import build_pipeline
from paperpods.config import DEFAULT_GEMINI_TTS_STYLE, Settings, load_settings


@pytest.fixture(autouse=True)
def _isolate_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERPODS_CONFIG_PATH", str(tmp_path / "isolated-config.toml"))
    for key in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ELEVENLABS_API_KEY",
        "OPENAI_MODEL",
        "GEMINI_TTS_STYLE",
    ):
        monkeypatch.delenv(key, raising=False)


def _base_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        llm_provider="openai",
        openai_api_key="openai-key",
        openai_model="gpt-4.1-mini",
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        script_length_mode="capped",
        tts_provider="elevenlabs",
        elevenlabs_api_key="eleven-key",
        elevenlabs_voice_id="voice",
        elevenlabs_model_id="model",
        gemini_tts_model="gemini-3.8-flash-tts",
        gemini_tts_voice_name="Bodi",
        gemini_tts_style=None,
        gemini_tts_output_format="mp3",
    )


def test_build_pipeline_uses_elevenlabs_provider(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path)
    pipeline = build_pipeline(settings)
    assert pipeline._llm.provider_name == "openai"
    assert pipeline._tts is not None
    assert pipeline._tts.provider_name == "elevenlabs"


def test_build_pipeline_uses_gemini_llm_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeGeminiProvider:
        provider_name = "gemini"

        def __init__(self, *, api_key: str, model_name: str) -> None:
            self.model_name = model_name

        def generate_script(self, *, system_prompt: str, user_prompt: str) -> str:
            return "ok"

    monkeypatch.setattr("paperpods.app.GoogleGeminiProvider", FakeGeminiProvider)
    settings = _base_settings(tmp_path)
    settings.llm_provider = "gemini"
    settings.gemini_api_key = "gemini-key"
    settings.openai_api_key = None
    pipeline = build_pipeline(settings)
    assert pipeline._llm.provider_name == "gemini"


def test_build_pipeline_uses_gemini_provider(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path)
    settings.tts_provider = "gemini"
    settings.gemini_api_key = "gemini-key"
    settings.elevenlabs_api_key = None
    pipeline = build_pipeline(settings)
    assert pipeline._tts is not None
    assert pipeline._tts.provider_name == "gemini"
    assert pipeline._tts.audio_extension == "mp3"


def test_build_pipeline_rejects_unknown_llm_provider(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path)
    settings.llm_provider = "unknown-provider"
    with pytest.raises(RuntimeError, match="Unsupported PAPERPODS_LLM_PROVIDER"):
        build_pipeline(settings)


def test_build_pipeline_rejects_unknown_tts_provider(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path)
    settings.tts_provider = "unknown-provider"
    with pytest.raises(RuntimeError, match="Unsupported PAPERPODS_TTS_PROVIDER"):
        build_pipeline(settings)


def test_load_settings_defaults_to_british_gemini_tts_style(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_TTS_STYLE", raising=False)

    settings = load_settings()

    assert settings.gemini_tts_style == DEFAULT_GEMINI_TTS_STYLE


def test_load_settings_uses_keyring_when_env_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr("paperpods.config._read_secret_from_keyring", lambda name: f"{name}-keyring")

    settings = load_settings()

    assert settings.openai_api_key == "OPENAI_API_KEY-keyring"
    assert settings.gemini_api_key == "GEMINI_API_KEY-keyring"
    assert settings.elevenlabs_api_key == "ELEVENLABS_API_KEY-keyring"


def test_load_settings_dotenv_overrides_keyring_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=dotenv-openai\nGEMINI_API_KEY=dotenv-gemini\nELEVENLABS_API_KEY=dotenv-eleven\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("paperpods.config._read_secret_from_keyring", lambda _name: "from-keyring")

    settings = load_settings()

    assert settings.openai_api_key == "dotenv-openai"
    assert settings.gemini_api_key == "dotenv-gemini"
    assert settings.elevenlabs_api_key == "dotenv-eleven"


def test_load_settings_env_overrides_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=dotenv-openai",
                "GEMINI_API_KEY=dotenv-gemini",
                "OPENAI_MODEL=gpt-from-dotenv",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "shell-openai")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-from-shell")
    monkeypatch.setattr("paperpods.config._read_secret_from_keyring", lambda _name: "from-keyring")

    settings = load_settings()

    assert settings.openai_api_key == "shell-openai"
    assert settings.openai_model == "gpt-from-shell"
    # Unset in shell env -> falls back to .env (still overriding keyring)
    assert settings.gemini_api_key == "dotenv-gemini"
