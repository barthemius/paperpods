from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from dotenv import find_dotenv, load_dotenv

from .prompts import FORMULA_POLICY_GUIDANCE, SCRIPT_STYLE_GUIDANCE

DEFAULT_DATA_DIR = "~/.paperpods"
DEFAULT_LLM_PROVIDER = "openai"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_SCRIPT_LENGTH_MODE = "capped"
DEFAULT_SCRIPT_STYLE = "single-narrator-15-20min"
DEFAULT_FORMULA_POLICY = "conceptual-plus-key-variables"
DEFAULT_TTS_PROVIDER = "elevenlabs"
DEFAULT_ELEVENLABS_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"
DEFAULT_ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"
DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_GEMINI_TTS_VOICE_NAME = "Bodi"
DEFAULT_GEMINI_TTS_STYLE = "natural, clear Received Pronunciation British English"
DEFAULT_GEMINI_TTS_OUTPUT_FORMAT = "mp3"

KEYRING_SERVICE_NAME = "paperpods"
SECRET_KEY_NAMES = ("OPENAI_API_KEY", "GEMINI_API_KEY", "ELEVENLABS_API_KEY")

LLM_PROVIDERS = ("openai", "gemini")
TTS_PROVIDERS = ("elevenlabs", "gemini")
SCRIPT_LENGTH_MODES = ("capped", "unlimited")
GEMINI_TTS_OUTPUT_FORMATS = ("mp3", "wav")
SCRIPT_STYLES = tuple(SCRIPT_STYLE_GUIDANCE.keys())
FORMULA_POLICIES = tuple(FORMULA_POLICY_GUIDANCE.keys())


def _strip_lower(value: str) -> str:
    return value.strip().lower()


def _strip_text(value: str) -> str:
    return value.strip()


@dataclass(frozen=True, slots=True)
class _SettingSpec:
    attr: str
    section: str
    toml_key: str
    env_var: str
    default: str
    normalize: Callable[[str], str] = _strip_text


_SETTING_SPECS: tuple[_SettingSpec, ...] = (
    _SettingSpec("data_dir_raw", "general", "data_dir", "PAPERPODS_DATA_DIR", DEFAULT_DATA_DIR),
    _SettingSpec("llm_provider", "llm", "provider", "PAPERPODS_LLM_PROVIDER", DEFAULT_LLM_PROVIDER, _strip_lower),
    _SettingSpec("openai_model", "llm", "openai_model", "OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
    _SettingSpec("gemini_model", "llm", "gemini_model", "GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    _SettingSpec(
        "script_length_mode",
        "script",
        "length_mode",
        "PAPERPODS_SCRIPT_LENGTH_MODE",
        DEFAULT_SCRIPT_LENGTH_MODE,
        _strip_lower,
    ),
    _SettingSpec("style", "script", "style", "PAPERPODS_STYLE", DEFAULT_SCRIPT_STYLE, _strip_lower),
    _SettingSpec(
        "formula_policy",
        "script",
        "formula_policy",
        "PAPERPODS_FORMULA_POLICY",
        DEFAULT_FORMULA_POLICY,
        _strip_lower,
    ),
    _SettingSpec("tts_provider", "tts", "provider", "PAPERPODS_TTS_PROVIDER", DEFAULT_TTS_PROVIDER, _strip_lower),
    _SettingSpec("elevenlabs_voice_id", "tts", "elevenlabs_voice_id", "ELEVENLABS_VOICE_ID", DEFAULT_ELEVENLABS_VOICE_ID),
    _SettingSpec("elevenlabs_model_id", "tts", "elevenlabs_model_id", "ELEVENLABS_MODEL_ID", DEFAULT_ELEVENLABS_MODEL_ID),
    _SettingSpec("gemini_tts_model", "tts", "gemini_model", "GEMINI_TTS_MODEL", DEFAULT_GEMINI_TTS_MODEL),
    _SettingSpec("gemini_tts_voice_name", "tts", "gemini_voice_name", "GEMINI_TTS_VOICE_NAME", DEFAULT_GEMINI_TTS_VOICE_NAME),
    _SettingSpec("gemini_tts_style", "tts", "gemini_style", "GEMINI_TTS_STYLE", DEFAULT_GEMINI_TTS_STYLE),
    _SettingSpec(
        "gemini_tts_output_format",
        "tts",
        "gemini_output_format",
        "GEMINI_TTS_OUTPUT_FORMAT",
        DEFAULT_GEMINI_TTS_OUTPUT_FORMAT,
        _strip_lower,
    ),
)


@dataclass(slots=True)
class Settings:
    data_dir: Path
    llm_provider: str
    openai_api_key: str | None
    openai_model: str
    gemini_api_key: str | None
    gemini_model: str
    script_length_mode: str
    tts_provider: str
    elevenlabs_api_key: str | None
    elevenlabs_voice_id: str
    elevenlabs_model_id: str
    gemini_tts_model: str
    gemini_tts_voice_name: str
    gemini_tts_style: str | None
    gemini_tts_output_format: str
    style: str = DEFAULT_SCRIPT_STYLE
    formula_policy: str = DEFAULT_FORMULA_POLICY


def get_config_path() -> Path:
    """Return the path to PaperPods' non-secret TOML configuration file."""
    explicit_path = os.getenv("PAPERPODS_CONFIG_PATH")
    if explicit_path and explicit_path.strip():
        return Path(explicit_path.strip()).expanduser()

    xdg_config_home = os.getenv("XDG_CONFIG_HOME")
    if xdg_config_home and xdg_config_home.strip():
        return Path(xdg_config_home.strip()).expanduser() / "paperpods" / "config.toml"

    return Path.home() / ".config" / "paperpods" / "config.toml"


def _load_config_toml(config_path: Path) -> dict[str, object]:
    if not config_path.exists():
        return {}
    try:
        content = config_path.read_text(encoding="utf-8")
        parsed = tomllib.loads(content)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeError(f"Failed to read config file {config_path}: {exc}") from exc
    return parsed if isinstance(parsed, dict) else {}


def _extract_toml_value(config_data: dict[str, object], spec: _SettingSpec) -> str | None:
    section_obj = config_data.get(spec.section)
    raw: object | None = None
    if isinstance(section_obj, dict) and spec.toml_key in section_obj:
        raw = section_obj[spec.toml_key]
    elif spec.attr in config_data:
        raw = config_data[spec.attr]

    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def load_settings(*, config_path: Path | None = None) -> Settings:
    """Load settings from config.toml, environment variables, .env, keyring, and defaults."""
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path=dotenv_path, override=False)

    resolved_config_path = config_path or get_config_path()
    config_data = _load_config_toml(resolved_config_path)

    resolved: dict[str, str] = {}
    for spec in _SETTING_SPECS:
        toml_val = _extract_toml_value(config_data, spec)
        env_val = os.getenv(spec.env_var)
        raw_value = toml_val if toml_val is not None else (env_val if env_val is not None and env_val.strip() else spec.default)
        normalized = spec.normalize(raw_value)
        resolved[spec.attr] = normalized or spec.normalize(spec.default)

    return Settings(
        data_dir=Path(resolved["data_dir_raw"]).expanduser(),
        llm_provider=resolved["llm_provider"],
        openai_api_key=_read_secret("OPENAI_API_KEY"),
        openai_model=resolved["openai_model"],
        gemini_api_key=_read_secret("GEMINI_API_KEY"),
        gemini_model=resolved["gemini_model"],
        script_length_mode=resolved["script_length_mode"],
        tts_provider=resolved["tts_provider"],
        elevenlabs_api_key=_read_secret("ELEVENLABS_API_KEY"),
        elevenlabs_voice_id=resolved["elevenlabs_voice_id"],
        elevenlabs_model_id=resolved["elevenlabs_model_id"],
        gemini_tts_model=resolved["gemini_tts_model"],
        gemini_tts_voice_name=resolved["gemini_tts_voice_name"],
        gemini_tts_style=resolved["gemini_tts_style"],
        gemini_tts_output_format=resolved["gemini_tts_output_format"],
        style=resolved["style"],
        formula_policy=resolved["formula_policy"],
    )


def _toml_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\b", "\\b")
        .replace("\f", "\\f")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def write_config_toml(values: dict[str, str], *, config_path: Path | None = None) -> Path:
    """Persist non-secret settings to config.toml and return the written path."""
    target_path = config_path or get_config_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    sections: dict[str, list[tuple[str, str]]] = {}
    for spec in _SETTING_SPECS:
        raw_val = values.get(spec.attr, spec.default)
        normalized = spec.normalize(raw_val) or spec.normalize(spec.default)
        sections.setdefault(spec.section, []).append((spec.toml_key, normalized))

    lines = [
        "# PaperPods non-secret configuration (API keys are stored in OS keyring or .env).",
        "",
    ]
    for section_name, entries in sections.items():
        lines.append(f"[{section_name}]")
        for key, val in entries:
            lines.append(f"{key} = {_toml_quote(val)}")
        lines.append("")

    target_path.write_text("\n".join(lines), encoding="utf-8")
    return target_path


def get_secret_source(name: str) -> str | None:
    """Return 'env' if set via environment/.env, 'keyring' if in keyring, or None."""
    if os.getenv(name):
        return "env"
    if _read_secret_from_keyring(name):
        return "keyring"
    return None


def save_secret_to_keyring(name: str, value: str) -> tuple[bool, str | None]:
    """Store a secret in the OS keyring. Returns (success, error_message)."""
    try:
        import keyring
    except ImportError as exc:
        return False, str(exc)

    try:
        keyring.set_password(KEYRING_SERVICE_NAME, name, value)
        return True, None
    except Exception as exc:
        return False, str(exc)


def delete_secret_from_keyring(name: str) -> tuple[bool, str | None]:
    """Remove a secret from the OS keyring if present. Returns (success, error_message)."""
    try:
        import keyring
    except ImportError as exc:
        return False, str(exc)

    try:
        keyring.delete_password(KEYRING_SERVICE_NAME, name)
        return True, None
    except Exception as exc:
        err_name = type(exc).__name__
        if err_name == "PasswordDeleteError":
            return True, None
        return False, str(exc)


def upsert_dotenv_secrets(secrets: dict[str, str], dotenv_path: Path | None = None) -> Path:
    """Write or update secret keys in a .env file with restrictive permissions."""
    existing = find_dotenv(usecwd=True)
    target = dotenv_path or (Path(existing) if existing else Path.cwd() / ".env")
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    remaining = dict(secrets)
    updated_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            updated_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            updated_lines.append(f"{key}={_format_dotenv_value(remaining.pop(key))}")
        else:
            updated_lines.append(line)

    for key, val in remaining.items():
        updated_lines.append(f"{key}={_format_dotenv_value(val)}")

    target.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def _format_dotenv_value(value: str) -> str:
    if any(ch.isspace() or ch in ('#', '"', "'") for ch in value):
        return _toml_quote(value)
    return value


def _read_secret(name: str) -> str | None:
    from_env = os.getenv(name)
    if from_env:
        return from_env
    return _read_secret_from_keyring(name)


def _read_secret_from_keyring(name: str) -> str | None:
    try:
        import keyring
    except ImportError:
        return None

    try:
        return keyring.get_password(KEYRING_SERVICE_NAME, name)
    except Exception:
        return None
