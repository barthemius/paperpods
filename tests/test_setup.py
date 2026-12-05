from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from paperpods.cli import app
from paperpods.config import get_config_path, load_settings, write_config_toml
from paperpods.pipeline import ProcessResult

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolate_env_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PAPERPODS_CONFIG_PATH", str(tmp_path / "config" / "config.toml"))
    for key in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ELEVENLABS_API_KEY",
        "PAPERPODS_LLM_PROVIDER",
        "PAPERPODS_TTS_PROVIDER",
        "PAPERPODS_SCRIPT_LENGTH_MODE",
        "PAPERPODS_STYLE",
        "PAPERPODS_FORMULA_POLICY",
        "PAPERPODS_DATA_DIR",
        "OPENAI_MODEL",
        "GEMINI_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_config_toml_overrides_dotenv_for_non_secrets_but_never_loads_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "PAPERPODS_LLM_PROVIDER=openai",
                "OPENAI_MODEL=gpt-from-dotenv",
                "PAPERPODS_STYLE=single-narrator-8-12min",
                "OPENAI_API_KEY=secret-from-dotenv",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config_file = get_config_path()
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        "\n".join(
            [
                "[llm]",
                'provider = "gemini"',
                'gemini_model = "gemini-2.5-pro"',
                'openai_api_key = "should-be-ignored"',
                "",
                "[script]",
                'length_mode = "unlimited"',
                'style = "two-host-dialogue-15-20min"',
                'formula_policy = "detailed-derivation-summary"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("paperpods.config._read_secret_from_keyring", lambda _name: None)

    settings = load_settings()

    assert settings.llm_provider == "gemini"
    assert settings.gemini_model == "gemini-2.5-pro"
    assert settings.script_length_mode == "unlimited"
    assert settings.style == "two-host-dialogue-15-20min"
    assert settings.formula_policy == "detailed-derivation-summary"
    # .env still provides openai_model since config.toml did not set it
    assert settings.openai_model == "gpt-from-dotenv"
    # Secrets never come from config.toml
    assert settings.openai_api_key == "secret-from-dotenv"


def test_get_config_path_uses_xdg_config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAPERPODS_CONFIG_PATH", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    assert get_config_path() == tmp_path / "xdg" / "paperpods" / "config.toml"


def test_setup_command_writes_config_toml_and_keyring_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored_secrets: dict[str, str] = {}

    monkeypatch.setattr(
        "paperpods.config._read_secret_from_keyring",
        lambda name: stored_secrets.get(name),
    )

    def fake_save_secret(name: str, value: str) -> tuple[bool, str | None]:
        stored_secrets[name] = value
        return True, None

    monkeypatch.setattr("paperpods.setup.save_secret_to_keyring", fake_save_secret)

    inputs = "\n".join(
        [
            "openai",  # LLM provider
            "gpt-4.1",  # OpenAI model
            "sk-test-openai",  # OpenAI API key
            "elevenlabs",  # TTS provider
            "el-test-key",  # ElevenLabs API key
            "voice-123",  # ElevenLabs voice ID
            "eleven_turbo_v2_5",  # ElevenLabs model ID
            "unlimited",  # script length mode
            "two-host-dialogue-15-20min",  # default style
            "high-level-only",  # default formula policy
            str(tmp_path / "data"),  # data dir
        ]
    ) + "\n"

    result = runner.invoke(app, ["setup"], input=inputs)

    assert result.exit_code == 0, result.output
    config_file = get_config_path()
    assert config_file.exists()

    raw_text = config_file.read_text(encoding="utf-8")
    assert "sk-test-openai" not in raw_text
    assert "el-test-key" not in raw_text

    parsed = tomllib.loads(raw_text)
    assert parsed["llm"]["provider"] == "openai"
    assert parsed["llm"]["openai_model"] == "gpt-4.1"
    assert parsed["tts"]["provider"] == "elevenlabs"
    assert parsed["tts"]["elevenlabs_voice_id"] == "voice-123"
    assert parsed["script"]["length_mode"] == "unlimited"
    assert parsed["script"]["style"] == "two-host-dialogue-15-20min"
    assert parsed["script"]["formula_policy"] == "high-level-only"

    assert stored_secrets == {
        "OPENAI_API_KEY": "sk-test-openai",
        "ELEVENLABS_API_KEY": "el-test-key",
    }

    loaded = load_settings()
    assert loaded.openai_model == "gpt-4.1"
    assert loaded.style == "two-host-dialogue-15-20min"
    assert loaded.formula_policy == "high-level-only"
    assert loaded.openai_api_key == "sk-test-openai"
    assert loaded.elevenlabs_api_key == "el-test-key"


def test_setup_command_gemini_llm_and_tts_prompts_key_once_and_revalidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored_secrets: dict[str, str] = {}
    monkeypatch.setattr("paperpods.config._read_secret_from_keyring", lambda name: stored_secrets.get(name))
    monkeypatch.setattr(
        "paperpods.setup.save_secret_to_keyring",
        lambda name, val: (stored_secrets.setdefault(name, val) == val, None),
    )

    inputs = "\n".join(
        [
            "invalid-llm",  # invalid choice triggers re-prompt
            "gemini",
            "gemini-2.5-pro",
            "gem-key-123",
            "gemini",  # TTS provider (should NOT prompt for GEMINI_API_KEY again)
            "gemini-3.8-flash-tts",
            "Aoede",
            "warm British narrator",
            "wav",
            "capped",
            "single-narrator-8-12min",
            "conceptual-plus-key-variables",
            "~/.paperpods",
        ]
    ) + "\n"

    result = runner.invoke(app, ["setup"], input=inputs)

    assert result.exit_code == 0, result.output
    assert "Invalid choice" in result.output
    assert stored_secrets == {"GEMINI_API_KEY": "gem-key-123"}

    loaded = load_settings()
    assert loaded.llm_provider == "gemini"
    assert loaded.tts_provider == "gemini"
    assert loaded.gemini_tts_voice_name == "Aoede"
    assert loaded.gemini_tts_style == "warm British narrator"
    assert loaded.gemini_tts_output_format == "wav"
    assert loaded.style == "single-narrator-8-12min"


def test_setup_command_offers_dotenv_fallback_when_keyring_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("paperpods.config._read_secret_from_keyring", lambda _name: None)
    monkeypatch.setattr(
        "paperpods.setup.save_secret_to_keyring",
        lambda _name, _val: (False, "No recommended backend was available."),
    )

    inputs = "\n".join(
        [
            "openai",
            "gpt-4.1-mini",
            "sk-fallback-key",
            "elevenlabs",
            "",  # skip elevenlabs key
            "voice-id",
            "eleven_multilingual_v2",
            "capped",
            "single-narrator-15-20min",
            "conceptual-plus-key-variables",
            "~/.paperpods",
            "y",  # confirm writing .env fallback
        ]
    ) + "\n"

    result = runner.invoke(app, ["setup"], input=inputs)

    assert result.exit_code == 0, result.output
    assert "OS keyring is unavailable" in result.output
    dotenv_file = tmp_path / ".env"
    assert dotenv_file.exists()
    assert "OPENAI_API_KEY=sk-fallback-key" in dotenv_file.read_text(encoding="utf-8")


def test_process_command_uses_config_defaults_and_allows_cli_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_config_toml(
        {
            "llm_provider": "openai",
            "style": "two-host-dialogue-15-20min",
            "formula_policy": "high-level-only",
            "script_length_mode": "unlimited",
        }
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    captured_calls: list[dict[str, object]] = []

    class FakePipeline:
        def process(self, **kwargs: object) -> ProcessResult:
            captured_calls.append(kwargs)
            return ProcessResult(
                job_id="job-1",
                script_path=tmp_path / "script.txt",
                audio_path=None,
                cached=False,
            )

    monkeypatch.setattr("paperpods.cli.build_pipeline", lambda _settings: FakePipeline())

    res_default = runner.invoke(app, ["process", str(pdf)])
    assert res_default.exit_code == 0, res_default.output
    assert captured_calls[0]["style"] == "two-host-dialogue-15-20min"
    assert captured_calls[0]["formula_policy"] == "high-level-only"
    assert captured_calls[0]["script_length_mode"] == "unlimited"

    res_override = runner.invoke(
        app,
        [
            "process",
            str(pdf),
            "--style",
            "single-narrator-8-12min",
            "--formula-policy",
            "detailed-derivation-summary",
            "--script-length-mode",
            "capped",
        ],
    )
    assert res_override.exit_code == 0, res_override.output
    assert captured_calls[1]["style"] == "single-narrator-8-12min"
    assert captured_calls[1]["formula_policy"] == "detailed-derivation-summary"
    assert captured_calls[1]["script_length_mode"] == "capped"
