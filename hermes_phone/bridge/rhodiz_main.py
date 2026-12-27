"""``python -m hermes_phone.bridge.rhodiz_main``: the RHODIZ production entrypoint.

Serves the bridge with the LOCAL voice engine bound to the real house stack:

- VAD: Silero (the core's pinned model, fingerprint-verified at load).
- ASR/TTS: the core's authenticated loopback audio bridge (Nemotron /
  PocketTTS cloned voice) - the same endpoints the Hermes gateway plugins use.
- Resident: the providers-layer chat/completions client (Strata on the hub).
- Secrets & policy (Twilio trio, PUBLIC_BASE_URL, allowlist, transcripts
  toggle): resolved from the core's encrypted settings store via
  ``CoreSettingsResolver`` - never from plaintext files, never hardcoded -
  and re-resolved on an interval; when a resolved value changes, the live
  settings object is updated in place (names of changed keys are logged,
  never values), so the web admin governs without a restart.

Fail-closed throughout: with no Twilio credentials in the store the bridge
still serves /healthz (a supervisor must not crash-loop it) while every dial
and every Twilio webhook is refused, exactly as the upstream entrypoint
behaves with missing env. Engine prerequisites are checked per call bundle:
a missing Silero model or audio token kills the call, never the service.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time

from .app import create_app
from .core_engines import CoreAsr, CoreTts, SileroVad, read_service_token
from .core_settings import (KEY_MAP, CoreSettingsResolver, ResolvingEnviron,
                            master_key_from_env_file)
from .local_engines import ChatCompletionsResident
from .local_realtime import EngineBundle, make_local_connect
from .settings import BridgeSettings

log = logging.getLogger(__name__)

_RESOLVED_FIELDS = {
    "TWILIO_ACCOUNT_SID": "twilio_account_sid",
    "TWILIO_AUTH_TOKEN": "twilio_auth_token",
    "TWILIO_FROM_NUMBER": "twilio_from_number",
    "PUBLIC_BASE_URL": "public_base_url",
}


def bundle_from_core(settings: BridgeSettings) -> EngineBundle:
    """Production bundle: every engine real, bound to the house stack.

    Raises (failing the call, closed) when a prerequisite is absent - a call
    must never silently run on substitute ears/voice.
    """
    if not settings.silero_model_path:
        raise RuntimeError("Silero VAD model path is not configured "
                           "(RHODIZ_PHONE_SILERO_MODEL)")
    if not settings.audio_token_file or not read_service_token(settings.audio_token_file):
        raise RuntimeError("audio-bridge service token unavailable "
                           "(RHODIZ_PHONE_AUDIO_TOKEN_FILE)")
    if not settings.local_core_url:
        raise RuntimeError("resident core URL is not configured "
                           "(HERMES_PHONE_LOCAL_CORE_URL)")
    return EngineBundle(
        vad=SileroVad(settings.silero_model_path,
                      hangover_ms=settings.local_vad_hangover_ms,
                      min_speech_ms=settings.local_vad_min_speech_ms),
        asr=CoreAsr(base_url=settings.core_api_url,
                    token_file=settings.audio_token_file),
        tts=CoreTts(base_url=settings.core_api_url,
                    token_file=settings.audio_token_file),
        resident=ChatCompletionsResident(
            base_url=settings.local_core_url, model=settings.local_model,
            token_file=settings.local_core_token_file,
            disable_thinking=settings.local_disable_thinking),
    )


def apply_resolved(settings: BridgeSettings, resolved: dict[str, str]) -> list[str]:
    """Push a fresh settings-store snapshot into the live settings object.

    Returns the NAMES of the fields whose value changed (never values)."""
    changed: list[str] = []
    for name, field in _RESOLVED_FIELDS.items():
        value = resolved.get(name, "")
        if getattr(settings, field) != value:
            setattr(settings, field, value)
            changed.append(name)
    transcripts = resolved.get("HERMES_PHONE_STORE_TRANSCRIPTS")
    if transcripts is not None:
        flag = transcripts.strip() not in ("0", "false", "no", "off")
        if settings.store_transcripts != flag:
            settings.store_transcripts = flag
            changed.append("HERMES_PHONE_STORE_TRANSCRIPTS")
    settings.environ = {**settings.environ, **resolved}
    return changed


def build_settings(environ=None) -> tuple[BridgeSettings, ResolvingEnviron | None]:
    """Settings from the process env overlaid with the core settings store."""
    base = dict(os.environ if environ is None else environ)
    resolving: ResolvingEnviron | None = None
    if (base.get("RHODIZ_PHONE_SETTINGS_DB") or "").strip():
        resolver = CoreSettingsResolver(
            base["RHODIZ_PHONE_SETTINGS_DB"].strip(),
            lambda: master_key_from_env_file(base.get("RHODIZ_PHONE_MASTER_ENV_FILE", "")))
        resolving = ResolvingEnviron(base, resolver)
        settings = BridgeSettings.from_env(resolving)
        apply_resolved(settings, resolving.resolved)
        present = sorted(resolver.last_present)
        log.info("core settings resolved: present=%s errors=%s",
                 ",".join(present) or "-", resolver.last_errors or "-")
    else:
        settings = BridgeSettings.from_env(base)
        log.warning("RHODIZ_PHONE_SETTINGS_DB unset: running on process env only "
                    "(deployment doctrine expects the core settings store)")
    return settings, resolving


def _refresh_loop(settings: BridgeSettings, resolving: ResolvingEnviron,
                  stop: threading.Event) -> None:
    interval = max(5.0, settings.settings_refresh_s)
    while not stop.wait(interval):
        try:
            before = dict(resolving.resolved)
            resolving.refresh()
            if resolving.resolved != before:
                changed = apply_resolved(settings, resolving.resolved)
                if changed:
                    log.info("core settings changed: %s", ",".join(sorted(changed)))
        except Exception:  # noqa: BLE001 - a failed refresh keeps prior values
            log.exception("core settings refresh failed; keeping previous values")


def main() -> int:
    import uvicorn

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings, resolving = build_settings()
    missing = settings.missing_env()
    if missing:
        print("hermes-phone bridge (RHODIZ): WARNING missing configuration "
              "(calls will be refused): " + ", ".join(missing),
              file=sys.stderr, flush=True)
    stop = threading.Event()
    if resolving is not None:
        threading.Thread(target=_refresh_loop, args=(settings, resolving, stop),
                         daemon=True, name="core-settings-refresh").start()
    started = time.time()
    log.info("hermes-phone bridge (RHODIZ) starting on %s:%s after %.1fs of setup",
             settings.host, settings.port, time.time() - started)
    uvicorn.run(create_app(settings,
                           realtime_connect=make_local_connect(bundle_from_core)),
                host=settings.host, port=settings.port, log_level="info")
    stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
