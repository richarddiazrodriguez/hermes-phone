"""Bridge settings. Secrets come only from the environment; nothing here is logged."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from .. import mode as modemod
from .. import secrets as secretsmod

DEFAULT_MODEL = "gpt-realtime-2.1"
DEFAULT_VOICE = "marin"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
TWILIO_ENV = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER")


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    try:
        return float(env.get(name) or default)
    except (TypeError, ValueError):
        return default


@dataclass
class BridgeSettings:
    public_base_url: str = ""
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""
    openai_api_key: str = ""
    model: str = DEFAULT_MODEL
    voice: str = DEFAULT_VOICE
    db_path: str = ""
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    store_transcripts: bool = True
    token_ttl_s: float = 60.0
    start_timeout_s: float = 10.0
    tick_s: float = 0.5
    wrapup_lead_s: float = 30.0
    end_grace_s: float = 4.0
    opening_wait_s: float = 2.5  # silent answerer: speak first after this long
    question_timeout_s: int = 75  # fallback; the brief's limits.question_timeout_s wins
    question_poll_s: float = 0.25  # how often the bridge looks for the user's answer (<= 0.5)
    filler_every_s: float = 15.0
    closing_max_s: float = 15.0  # longest wait for the spoken callback line before hanging up
    # local voice engine (fork): resident via the core providers layer, no OpenAI.
    engine: str = "openai"  # "openai" (upstream) | "local" (RHODIZ stack)
    local_core_url: str = ""  # chat/completions base of the resident; effective config
    local_core_token_file: str = ""  # 0600 credential file for the loopback bridge
    local_model: str = "resident"
    local_disable_thinking: bool = False  # phone turns: no long reasoning pauses
    local_vad_threshold: float = 0.015
    local_vad_hangover_ms: int = 300
    local_vad_min_speech_ms: int = 60
    # RHODIZ deployment bindings (fork): pointers only - paths and loopback
    # URLs, never secret values. Secrets/policy resolve from the core's
    # encrypted settings store (see core_settings.py).
    core_api_url: str = "http://127.0.0.1:8080"  # core API (ASR/TTS bridge)
    audio_token_file: str = ""  # 0600 service-token file for the audio bridge
    silero_model_path: str = ""  # Silero VAD .onnx (fingerprint-verified)
    settings_db_path: str = ""  # core ajustes_sistema SQLite (read-only)
    master_env_file: str = ""  # custody file holding RHODIZ_MASTER_KEY
    settings_refresh_s: float = 30.0
    environ: Mapping[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> BridgeSettings:
        env = os.environ if environ is None else environ  # non-secret config only
        secret = lambda name: secretsmod.get(name, environ)  # noqa: E731  profile-scoped route
        bind_all = bool(env.get("PORT")) and not env.get("HERMES_PHONE_BRIDGE_HOST")
        port_raw = env.get("HERMES_PHONE_BRIDGE_PORT") or env.get("PORT") or str(DEFAULT_PORT)
        try:
            port = int(port_raw)
        except ValueError:
            port = DEFAULT_PORT
        return cls(
            public_base_url=secret("PUBLIC_BASE_URL").strip().rstrip("/"),
            twilio_account_sid=secret("TWILIO_ACCOUNT_SID"),
            twilio_auth_token=secret("TWILIO_AUTH_TOKEN"),
            twilio_from_number=secret("TWILIO_FROM_NUMBER"),
            openai_api_key=secret("OPENAI_API_KEY"),
            model=env.get("HERMES_PHONE_MODEL") or DEFAULT_MODEL,
            voice=env.get("HERMES_PHONE_VOICE") or DEFAULT_VOICE,
            db_path=env.get("HERMES_PHONE_DB_PATH") or env.get("HERMES_PHONE_DB") or "",
            host=env.get("HERMES_PHONE_BRIDGE_HOST") or ("0.0.0.0" if bind_all else DEFAULT_HOST),  # noqa: S104
            port=port,
            store_transcripts=(env.get("HERMES_PHONE_STORE_TRANSCRIPTS", "1").strip().lower()
                               not in ("0", "false", "no", "off")),
            engine=(env.get("HERMES_PHONE_ENGINE") or "openai").strip().lower(),
            local_core_url=(env.get("HERMES_PHONE_LOCAL_CORE_URL") or "").strip().rstrip("/"),
            local_core_token_file=(env.get("HERMES_PHONE_LOCAL_CORE_TOKEN_FILE")
                                   or "").strip(),
            local_model=env.get("HERMES_PHONE_LOCAL_MODEL") or "resident",
            local_disable_thinking=(
                env.get("HERMES_PHONE_LOCAL_DISABLE_THINKING", "").strip().lower()
                in ("1", "true", "yes", "on")),
            core_api_url=(env.get("RHODIZ_PHONE_CORE_API_URL") or "http://127.0.0.1:8080").strip().rstrip("/"),
            audio_token_file=(env.get("RHODIZ_PHONE_AUDIO_TOKEN_FILE") or "").strip(),
            silero_model_path=(env.get("RHODIZ_PHONE_SILERO_MODEL") or "").strip(),
            settings_db_path=(env.get("RHODIZ_PHONE_SETTINGS_DB") or "").strip(),
            master_env_file=(env.get("RHODIZ_PHONE_MASTER_ENV_FILE") or "").strip(),
            settings_refresh_s=_float_env(env, "RHODIZ_PHONE_SETTINGS_REFRESH_S", 30.0),
            environ={**env, **{n: secret(n) for n in secretsmod.SECRET_NAMES}},
        )

    def missing_env(self) -> list[str]:
        """Names (never values) of required env vars that are unset."""
        pairs = {
            "TWILIO_ACCOUNT_SID": self.twilio_account_sid,
            "TWILIO_AUTH_TOKEN": self.twilio_auth_token,
            "TWILIO_FROM_NUMBER": self.twilio_from_number,
            "OPENAI_API_KEY": self.openai_api_key,
            "PUBLIC_BASE_URL": self.public_base_url,
        }
        chosen = modemod.resolve({**{k: v for k, v in pairs.items() if v},
                                  modemod.MODE_ENV: self.environ.get(modemod.MODE_ENV, "")})
        if self.engine == "local":  # the local engine never needs an OpenAI key
            local_pairs = {**pairs, "HERMES_PHONE_LOCAL_CORE_URL": self.local_core_url}
            if chosen.name == modemod.WEB:
                return [k for k in modemod.LOCAL_WEB_ENV if not local_pairs[k]]
            return [k for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
                                "TWILIO_FROM_NUMBER", "PUBLIC_BASE_URL",
                                "HERMES_PHONE_LOCAL_CORE_URL") if not local_pairs[k]]
        if chosen.name == modemod.WEB:  # web phone mode needs no Twilio at all
            return [k for k in modemod.WEB_ENV if not pairs[k]]
        return [k for k, v in pairs.items() if not v]

    def ws_base_url(self) -> str:
        base = self.public_base_url
        if base.startswith("https://"):
            return "wss://" + base[len("https://"):]
        if base.startswith("http://"):
            return "ws://" + base[len("http://"):]
        return base
