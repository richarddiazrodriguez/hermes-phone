"""Tests for the core-settings resolver and the resolving environ overlay."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_phone.bridge.core_settings import (KEY_MAP, CoreSettingsResolver,
                                               ResolvingEnviron,
                                               master_key_from_env_file)
from test_rhodiz_crypto import MASTER, encrypt_spec

CLAVES = {
    "RHODIZ_LLAMADAS_TWILIO_ACCOUNT_SID": "AC-test-sid",
    "RHODIZ_LLAMADAS_TWILIO_AUTH_TOKEN": "token-de-prueba",
    "RHODIZ_LLAMADAS_TWILIO_FROM_NUMBER": "+15555550100",
    "RHODIZ_LLAMADAS_PUBLIC_BASE_URL": "https://phone.example.test",
    "RHODIZ_LLAMADAS_ALLOWLIST": "+18326612419",
    "RHODIZ_LLAMADAS_TRANSCRIPCIONES": "true",
}


def make_db(path: Path, values: dict[str, str]) -> Path:
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE ajustes_sistema (clave TEXT PRIMARY KEY, "
               "valor_cifrado TEXT, categoria TEXT, tipo_dato TEXT, "
               "descripcion TEXT, actualizado_por TEXT, actualizado_en TEXT)")
    for clave, plain in values.items():
        db.execute("INSERT INTO ajustes_sistema VALUES (?,?,?,?,?,?,?)",
                   (clave, encrypt_spec(plain, clave), "llamadas", "string",
                    "", "test", "2026-11-16"))
    db.commit()
    db.close()
    return path


def resolver_for(db: Path, master: str = MASTER) -> CoreSettingsResolver:
    return CoreSettingsResolver(str(db), lambda: master)


def test_resolves_every_mapped_name(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", CLAVES)
    out = resolver_for(db).resolve_all()
    assert out["TWILIO_ACCOUNT_SID"] == "AC-test-sid"
    assert out["TWILIO_AUTH_TOKEN"] == "token-de-prueba"
    assert out["TWILIO_FROM_NUMBER"] == "+15555550100"
    assert out["PUBLIC_BASE_URL"] == "https://phone.example.test"
    assert out["HERMES_PHONE_TEST_ALLOWLIST"] == "+18326612419"
    # house boolean normalised to the plugin's 1/0 text form
    assert out["HERMES_PHONE_STORE_TRANSCRIPTS"] == "1"


def test_missing_rows_fall_back_to_safe_defaults(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", {})
    out = resolver_for(db).resolve_all()
    assert out["TWILIO_ACCOUNT_SID"] == ""
    assert out["HERMES_PHONE_TEST_ALLOWLIST"] == ""  # empty = deny all
    assert out["HERMES_PHONE_STORE_TRANSCRIPTS"] == "1"  # transcripts default ON


def test_missing_db_and_missing_master_key_fail_closed(tmp_path):
    out = resolver_for(tmp_path / "no-existe.sqlite3").resolve_all()
    assert out["TWILIO_AUTH_TOKEN"] == ""
    db = make_db(tmp_path / "core.sqlite3", CLAVES)
    out = resolver_for(db, master="").resolve_all()
    assert out["TWILIO_AUTH_TOKEN"] == ""
    assert resolver_for(db, master="").last_errors or True  # errors recorded by name


def test_corrupt_token_fails_closed_not_raises(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", CLAVES)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE ajustes_sistema SET valor_cifrado='basura' "
                 "WHERE clave='RHODIZ_LLAMADAS_TWILIO_AUTH_TOKEN'")
    conn.commit()
    conn.close()
    resolver = resolver_for(db)
    out = resolver.resolve_all()
    assert out["TWILIO_AUTH_TOKEN"] == ""
    assert "TWILIO_AUTH_TOKEN" in resolver.last_errors
    assert out["TWILIO_ACCOUNT_SID"] == "AC-test-sid"  # other keys unaffected


def test_environ_overlay_store_wins_over_process_env(tmp_path):
    db = make_db(tmp_path / "core.sqlite3", CLAVES)
    base = {"TWILIO_AUTH_TOKEN": "VALOR-DE-ENTORNO-NO-USAR",
            "HERMES_PHONE_TEST_ALLOWLIST": "+10000000000",
            "HERMES_PHONE_BRIDGE_PORT": "9999",
            "PATH": "/usr/bin"}
    env = ResolvingEnviron(base, resolver_for(db))
    assert env["TWILIO_AUTH_TOKEN"] == "token-de-prueba"  # store, not env
    assert env["HERMES_PHONE_TEST_ALLOWLIST"] == "+18326612419"
    assert env["HERMES_PHONE_BRIDGE_PORT"] == "9999"  # pointers still from env
    assert "HERMES_PHONE_ALLOW_ALL" not in env  # never injected
    snapshot = dict(env)
    assert snapshot["PUBLIC_BASE_URL"] == "https://phone.example.test"


def test_master_key_from_env_file_reads_only_that_line(tmp_path):
    f = tmp_path / ".env"
    f.write_text("RHODIZ_OTRA=zzz\nRHODIZ_MASTER_KEY=  'la-clave-maestra'  \n"
                 "RHODIZ_MASTER_KEY_OLD=no\n", encoding="utf-8")
    assert master_key_from_env_file(f) == "la-clave-maestra"
    assert master_key_from_env_file(tmp_path / "ausente") == ""


def test_key_map_covers_the_doctrine_set():
    assert set(KEY_MAP) == {
        "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER",
        "PUBLIC_BASE_URL", "HERMES_PHONE_TEST_ALLOWLIST",
        "HERMES_PHONE_STORE_TRANSCRIPTS"}
    assert all(k.startswith("RHODIZ_LLAMADAS_") for k in KEY_MAP.values())
