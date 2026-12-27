"""Tests for the RHODIZ production entrypoint wiring (bridge/rhodiz_main.py)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_phone.bridge import rhodiz_main
from hermes_phone.bridge.settings import BridgeSettings
from test_rhodiz_crypto import MASTER
from test_rhodiz_settings import CLAVES, make_db


def _env_file(tmp_path: Path) -> Path:
    f = tmp_path / ".env"
    f.write_text(f"RHODIZ_MASTER_KEY={MASTER}\nOTRO=1\n", encoding="utf-8")
    return f


def test_build_settings_resolves_from_core_store(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", CLAVES)
    envf = _env_file(tmp_path)
    settings, resolving = rhodiz_main.build_settings({
        "HERMES_PHONE_ENGINE": "local",
        "HERMES_PHONE_MODE": "twilio",
        "HERMES_PHONE_LOCAL_CORE_URL": "http://127.0.0.1:18090/v1",
        "RHODIZ_PHONE_SETTINGS_DB": str(db),
        "RHODIZ_PHONE_MASTER_ENV_FILE": str(envf),
    })
    assert resolving is not None
    assert settings.twilio_account_sid == "AC-test-sid"
    assert settings.twilio_auth_token == "token-de-prueba"
    assert settings.public_base_url == "https://phone.example.test"
    assert settings.missing_env() == []  # everything present in the store
    # the plugin reads the allowlist from settings.environ at call time
    from hermes_phone.safety import check_allowlist
    assert check_allowlist("+18326612419", settings.environ).ok
    assert not check_allowlist("+15550001111", settings.environ).ok


def test_build_settings_empty_store_fails_closed(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", {})
    envf = _env_file(tmp_path)
    settings, _ = rhodiz_main.build_settings({
        "HERMES_PHONE_ENGINE": "local",
        "HERMES_PHONE_MODE": "twilio",
        "HERMES_PHONE_LOCAL_CORE_URL": "http://127.0.0.1:18090/v1",
        "RHODIZ_PHONE_SETTINGS_DB": str(db),
        "RHODIZ_PHONE_MASTER_ENV_FILE": str(envf),
    })
    assert settings.missing_env() == [
        "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER",
        "PUBLIC_BASE_URL"]
    from hermes_phone.safety import check_allowlist
    assert not check_allowlist("+18326612419", settings.environ).ok


def test_apply_resolved_updates_live_fields_and_reports_names(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", {})
    envf = _env_file(tmp_path)
    settings, resolving = rhodiz_main.build_settings({
        "RHODIZ_PHONE_SETTINGS_DB": str(db),
        "RHODIZ_PHONE_MASTER_ENV_FILE": str(envf)})
    changed = rhodiz_main.apply_resolved(settings, {
        "TWILIO_ACCOUNT_SID": "AC-nuevo",
        "TWILIO_AUTH_TOKEN": "",
        "TWILIO_FROM_NUMBER": "",
        "PUBLIC_BASE_URL": "",
        "HERMES_PHONE_TEST_ALLOWLIST": "+18326612419",
        "HERMES_PHONE_STORE_TRANSCRIPTS": "0",
    })
    assert settings.twilio_account_sid == "AC-nuevo"
    assert settings.store_transcripts is False
    assert "TWILIO_ACCOUNT_SID" in changed
    assert "HERMES_PHONE_STORE_TRANSCRIPTS" in changed
    # applying the identical snapshot again changes nothing
    assert rhodiz_main.apply_resolved(settings, {
        "TWILIO_ACCOUNT_SID": "AC-nuevo",
        "TWILIO_AUTH_TOKEN": "",
        "TWILIO_FROM_NUMBER": "",
        "PUBLIC_BASE_URL": "",
        "HERMES_PHONE_TEST_ALLOWLIST": "+18326612419",
        "HERMES_PHONE_STORE_TRANSCRIPTS": "0",
    }) == []


def test_bundle_from_core_fails_closed_without_prerequisites(tmp_path):
    settings = BridgeSettings()
    with pytest.raises(RuntimeError, match="Silero"):
        rhodiz_main.bundle_from_core(settings)
    settings.silero_model_path = "/modelos/silero_vad.onnx"
    with pytest.raises(RuntimeError, match="token"):
        rhodiz_main.bundle_from_core(settings)
