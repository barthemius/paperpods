from __future__ import annotations

from pathlib import Path

import typer

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_GEMINI_TTS_STYLE,
    FORMULA_POLICIES,
    GEMINI_TTS_OUTPUT_FORMATS,
    LLM_PROVIDERS,
    SCRIPT_LENGTH_MODES,
    SCRIPT_STYLES,
    TTS_PROVIDERS,
    Settings,
    get_config_path,
    get_secret_source,
    load_settings,
    save_secret_to_keyring,
    upsert_dotenv_secrets,
    write_config_toml,
)


def _prompt_choice(label: str, choices: tuple[str, ...], default: str) -> str:
    """Prompt until the user selects one of the allowed choices."""
    normalized_default = default if default in choices else choices[0]
    choices_display = "/".join(choices)
    while True:
        raw = typer.prompt(f"{label} ({choices_display})", default=normalized_default)
        value = raw.strip().lower()
        if value in choices:
            return value
        typer.secho(
            f"Invalid choice '{raw}'. Choose one of: {', '.join(choices)}.",
            fg=typer.colors.YELLOW,
            err=True,
        )


def _prompt_text(label: str, default: str) -> str:
    """Prompt for a non-empty text value, falling back to default on blank input."""
    raw = typer.prompt(label, default=default)
    cleaned = raw.strip()
    return cleaned or default


def _prompt_secret(label: str, env_key: str) -> str | None:
    """Prompt for a masked API key, preserving existing secret when left blank."""
    source = get_secret_source(env_key)
    if source == "env":
        status = "currently set in env/.env; leave blank to keep"
    elif source == "keyring":
        status = "currently set in keyring; leave blank to keep"
    else:
        status = "not set; leave blank to skip"

    raw = typer.prompt(
        f"{label} ({status})",
        default="",
        hide_input=True,
        show_default=False,
    )
    cleaned = raw.strip()
    return cleaned or None


def _persist_secrets(new_secrets: dict[str, str]) -> tuple[list[str], Path | None]:
    """Save new secrets to keyring, offering .env fallback if keyring fails."""
    if not new_secrets:
        return [], None

    saved_to_keyring: list[str] = []
    failed: dict[str, str] = {}
    errors: list[str] = []

    for key, value in new_secrets.items():
        ok, err = save_secret_to_keyring(key, value)
        if ok:
            saved_to_keyring.append(key)
        else:
            failed[key] = value
            if err:
                errors.append(f"{key}: {err}")

    dotenv_written: Path | None = None
    if failed:
        typer.secho(
            "Warning: OS keyring is unavailable; could not store API key(s) in keyring.",
            fg=typer.colors.YELLOW,
            err=True,
        )
        for error_line in errors:
            typer.secho(f"  - {error_line}", fg=typer.colors.YELLOW, err=True)

        if typer.confirm("Save these API key(s) to a local .env file instead?", default=True):
            dotenv_written = upsert_dotenv_secrets(failed)
        else:
            typer.echo("Skipped writing .env. Set these environment variables before running:")
            for key in failed:
                typer.echo(f"  export {key}=<your-key>")

    return saved_to_keyring, dotenv_written


def run_setup_wizard(*, config_path: Path | None = None) -> Path:
    """Run interactive setup for PaperPods settings and credentials."""
    target_config_path = config_path or get_config_path()
    try:
        current: Settings = load_settings(config_path=target_config_path)
    except RuntimeError:
        current = load_settings(config_path=target_config_path.with_name("__nonexistent__.toml"))

    typer.echo("PaperPods interactive setup")
    typer.echo(f"Non-secret defaults will be saved to: {target_config_path}")
    typer.echo("")

    llm_provider = _prompt_choice("LLM provider", LLM_PROVIDERS, current.llm_provider)
    openai_model = current.openai_model
    gemini_model = current.gemini_model
    new_secrets: dict[str, str] = {}

    if llm_provider == "openai":
        openai_model = _prompt_text("OpenAI model", current.openai_model)
        if api_key := _prompt_secret("OpenAI API key", "OPENAI_API_KEY"):
            new_secrets["OPENAI_API_KEY"] = api_key
    else:
        gemini_model = _prompt_text("Gemini LLM model", current.gemini_model)
        if api_key := _prompt_secret("Gemini API key", "GEMINI_API_KEY"):
            new_secrets["GEMINI_API_KEY"] = api_key

    tts_provider = _prompt_choice("TTS provider", TTS_PROVIDERS, current.tts_provider)
    elevenlabs_voice_id = current.elevenlabs_voice_id
    elevenlabs_model_id = current.elevenlabs_model_id
    gemini_tts_model = current.gemini_tts_model
    gemini_tts_voice_name = current.gemini_tts_voice_name
    gemini_tts_style = current.gemini_tts_style or DEFAULT_GEMINI_TTS_STYLE
    gemini_tts_output_format = current.gemini_tts_output_format

    if tts_provider == "elevenlabs":
        if api_key := _prompt_secret("ElevenLabs API key", "ELEVENLABS_API_KEY"):
            new_secrets["ELEVENLABS_API_KEY"] = api_key
        elevenlabs_voice_id = _prompt_text("ElevenLabs voice ID", current.elevenlabs_voice_id)
        elevenlabs_model_id = _prompt_text("ElevenLabs model ID", current.elevenlabs_model_id)
    else:
        if "GEMINI_API_KEY" not in new_secrets and llm_provider != "gemini":
            if api_key := _prompt_secret("Gemini API key", "GEMINI_API_KEY"):
                new_secrets["GEMINI_API_KEY"] = api_key
        gemini_tts_model = _prompt_text("Gemini TTS model", current.gemini_tts_model)
        gemini_tts_voice_name = _prompt_text("Gemini TTS voice name", current.gemini_tts_voice_name)
        gemini_tts_style = _prompt_text(
            "Gemini TTS speech style",
            current.gemini_tts_style or DEFAULT_GEMINI_TTS_STYLE,
        )
        gemini_tts_output_format = _prompt_choice(
            "Gemini TTS output format",
            GEMINI_TTS_OUTPUT_FORMATS,
            current.gemini_tts_output_format,
        )

    script_length_mode = _prompt_choice(
        "Default script length mode",
        SCRIPT_LENGTH_MODES,
        current.script_length_mode,
    )
    style = _prompt_choice("Default script style", SCRIPT_STYLES, current.style)
    formula_policy = _prompt_choice(
        "Default formula policy",
        FORMULA_POLICIES,
        current.formula_policy,
    )

    default_data_dir = (
        DEFAULT_DATA_DIR
        if current.data_dir == Path(DEFAULT_DATA_DIR).expanduser()
        else str(current.data_dir)
    )
    data_dir_raw = _prompt_text("Data directory", default_data_dir)

    written_config = write_config_toml(
        {
            "data_dir_raw": data_dir_raw,
            "llm_provider": llm_provider,
            "openai_model": openai_model,
            "gemini_model": gemini_model,
            "script_length_mode": script_length_mode,
            "style": style,
            "formula_policy": formula_policy,
            "tts_provider": tts_provider,
            "elevenlabs_voice_id": elevenlabs_voice_id,
            "elevenlabs_model_id": elevenlabs_model_id,
            "gemini_tts_model": gemini_tts_model,
            "gemini_tts_voice_name": gemini_tts_voice_name,
            "gemini_tts_style": gemini_tts_style,
            "gemini_tts_output_format": gemini_tts_output_format,
        },
        config_path=target_config_path,
    )

    saved_to_keyring, dotenv_written = _persist_secrets(new_secrets)

    typer.echo("")
    typer.echo(f"Saved configuration: {written_config}")
    if saved_to_keyring:
        typer.echo(f"Saved secret(s) to OS keyring: {', '.join(saved_to_keyring)}")
    if dotenv_written is not None:
        typer.echo(f"Saved secret(s) to .env: {dotenv_written}")
    typer.echo("Try running: paperpods process <path-to-paper.pdf> --audio")
    return written_config
