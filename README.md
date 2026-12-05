# PaperPods

PaperPods is an open-source, **CLI-first** tool for busy scientists who want to keep up with research without spending large chunks of time reading papers at a desk.

It turns a PDF into an expert-level, audio-ready podcast script and optional spoken audio, so you can listen while commuting, doing chores, walking, or working out. The goal is simple: make secondary reading frictionless without flattening the scientific content into a dumbed-down summary.

## Why this exists

Researchers often discover interesting papers while browsing, but cannot always sit down and read them in depth. A growing part of the day is spent in transit, cleaning, cooking, or other low-attention tasks. PaperPods is built for that reality:

- listen to the gist and key contributions while driving
- hear the method and limitations explained in expert language
- keep the math meaningful by translating formulas into spoken English
- keep the content at a technical level suitable for researchers, not trivialized summaries

## What it does

- Extracts paper text from PDF files
- Uses an LLM to produce a 15–20 minute expert narration script
- Explains equation intent conceptually and defines key variables
- Renders spoken audio via ElevenLabs or Google Gemini TTS
- Stores local job history and artifacts for reproducibility
- Reuses cached results for the same paper
- Names generated files by article title instead of opaque hashes when possible

## Quick start

Install PaperPods globally with one command:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && uv tool install --from git+https://github.com/barthemius/paperpods.git paperpods
```

Then run interactive setup:

```bash
paperpods setup
```

`paperpods setup` walks you through choosing your LLM/TTS providers, models, voices, default script settings, and API keys (saving non-secret defaults to `~/.config/paperpods/config.toml` and API keys to your OS keyring).

Then process a paper:

```bash
paperpods process ./my-paper.pdf --audio
```

If you prefer local development from a cloned repo:

1. Install uv if you do not already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Configure settings interactively with `paperpods setup` (or copy `.env.example` to `.env` and fill credentials):

```bash
cp .env.example .env
# then edit .env with your keys
```

3. Install PaperPods as a regular shell command (one-time):

```bash
uv tool install --from . paperpods
```

4. Run it directly (no `uv run` prefix):

```bash
paperpods process ./my-paper.pdf --audio
```

For updates after pulling new changes:

```bash
uv tool install --from . --force paperpods
```

## Development workflow

```bash
uv sync --extra dev
uv run paperpods process ./my-paper.pdf --audio
```

`uv sync` includes `fonttools`, which is required for robust PDF font decoding during text extraction.

## CLI commands

- `paperpods setup` Interactive setup wizard for providers, models, voices, defaults, and API keys.
- `paperpods process <pdf_path> [--title ...] [--audio] [--style ...] [--formula-policy ...] [--script-length-mode capped|unlimited]`
- `paperpods tui` Open a lightweight browser for generated scripts and audio files.
- `paperpods status <job_id>`
- `paperpods list-jobs`
- `paperpods show-script <job_id> [--print-content]`

## Configuration and environment variables

Non-secret defaults can be stored in `~/.config/paperpods/config.toml` (or `$XDG_CONFIG_HOME/paperpods/config.toml`, or a custom path via `PAPERPODS_CONFIG_PATH`), created and updated by `paperpods setup`.

Precedence order:
- **Non-secret settings:** CLI flags > `~/.config/paperpods/config.toml` > environment variables > `.env` > built-in defaults
- **API keys (secrets):** environment variables > `.env` > OS keyring (`paperpods`) — secrets are never written to `config.toml`

Supported environment variables:

- `PAPERPODS_DATA_DIR` (default: `~/.paperpods`)
- `PAPERPODS_LLM_PROVIDER` (`openai` or `gemini`; default: `openai`)
- `PAPERPODS_SCRIPT_LENGTH_MODE` (`capped` or `unlimited`; default: `capped`)
- `PAPERPODS_STYLE` (`single-narrator-15-20min`, `single-narrator-8-12min`, or `two-host-dialogue-15-20min`; default: `single-narrator-15-20min`)
- `PAPERPODS_FORMULA_POLICY` (`conceptual-plus-key-variables`, `high-level-only`, or `detailed-derivation-summary`; default: `conceptual-plus-key-variables`)
- `OPENAI_API_KEY` (required when provider is `openai`)
- `OPENAI_MODEL` (default: `gpt-4.1-mini`)
- `GEMINI_API_KEY` (required when provider is `gemini`, and also used by Gemini TTS)
- `GEMINI_MODEL` (default: `gemini-2.5-flash`)
- `PAPERPODS_TTS_PROVIDER` (`elevenlabs` or `gemini`; default: `elevenlabs`)
- `ELEVENLABS_API_KEY` (required for audio generation when provider is `elevenlabs`)
- `ELEVENLABS_VOICE_ID` (default: `EXAVITQu4vr4xnSDxMaL`)
- `ELEVENLABS_MODEL_ID` (default: `eleven_multilingual_v2`)
- `GEMINI_TTS_MODEL` (default: `gemini-3.8-flash-tts`)
- `GEMINI_TTS_VOICE_NAME` (default: `Bodi`)
- `GEMINI_TTS_STYLE` (Gemini speech style metadata; default: `natural, clear Received Pronunciation British English`)
- `GEMINI_TTS_OUTPUT_FORMAT` (`mp3` or `wav`; default: `mp3`, MP3 conversion requires `ffmpeg`)

PaperPods automatically loads `.env` in the project directory when present.

If `.env` is missing (or a specific key is absent), PaperPods falls back to the OS keychain via `keyring`.
If your OS has no keyring backend (for example, headless Linux), `paperpods setup` warns and offers to save keys to `.env` instead.

Store keys in keyring (cross-platform):

```bash
python -m keyring set paperpods OPENAI_API_KEY
python -m keyring set paperpods GEMINI_API_KEY
python -m keyring set paperpods ELEVENLABS_API_KEY
```

## Caching behavior

PaperPods fingerprints each PDF and reuses existing script/audio artifacts from `~/.paperpods` when the same paper is requested again with the same model/style/formula settings.

## Notes

- The project includes a lightweight terminal UI for browsing generated scripts and audio files.
- Provider abstraction is in place for both LLM and TTS backends.
