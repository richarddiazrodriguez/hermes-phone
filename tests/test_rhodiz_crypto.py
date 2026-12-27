"""Tests for the RHODIZAJ2 settings-cipher port (bridge/settings_crypto.py).

The encryptor here is an INDEPENDENT reimplementation from the format spec
(magic | fmt | Argon2 params | salt | nonce | AES-256-GCM with the setting
key as AAD), so the module's decryptor is checked against a second
implementation - and the live cross-check against the core's own cifrar runs
at deployment time (evidence in the phase-2 report).
"""
from __future__ import annotations

import base64
import os

import pytest

from hermes_phone.bridge.settings_crypto import (MAGIC_ARGON, SettingsCryptoError,
                                                 decrypt_ajuste)

MASTER = "test-master-key-that-is-long-enough-32+chars"


def encrypt_spec(plaintext: str, clave: str, master: str = MASTER, *,
                 memory_cost: int = 65536, iterations: int = 3, lanes: int = 1) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = Argon2id(salt=salt, length=32, iterations=iterations, lanes=lanes,
                   memory_cost=memory_cost).derive(master.encode())
    ct = AESGCM(key).encrypt(nonce, plaintext.encode(), clave.encode())
    blob = (MAGIC_ARGON + bytes([1]) + memory_cost.to_bytes(4, "big")
            + iterations.to_bytes(4, "big") + bytes([lanes, 32, 16])
            + salt + nonce + ct)
    return base64.urlsafe_b64encode(blob).decode()


def test_round_trip_spanish_and_symbols():
    token = encrypt_spec("sí, +18326612419 — llamadas", "RHODIZ_LLAMADAS_ALLOWLIST")
    assert decrypt_ajuste(token, "RHODIZ_LLAMADAS_ALLOWLIST", MASTER) == \
        "sí, +18326612419 — llamadas"


def test_empty_token_is_empty_string():
    assert decrypt_ajuste("", "CUALQUIERA", MASTER) == ""


def test_wrong_clave_aad_fails():
    token = encrypt_spec("secreto", "RHODIZ_LLAMADAS_TWILIO_AUTH_TOKEN")
    with pytest.raises(RuntimeError):
        decrypt_ajuste(token, "RHODIZ_LLAMADAS_TWILIO_ACCOUNT_SID", MASTER)


def test_wrong_master_key_fails():
    token = encrypt_spec("secreto", "CLAVE")
    with pytest.raises(RuntimeError):
        decrypt_ajuste(token, "CLAVE", "otra-master-key-completamente-distinta")


def test_tampered_ciphertext_fails():
    token = encrypt_spec("secreto", "CLAVE")
    blob = bytearray(base64.urlsafe_b64decode(token))
    blob[-1] ^= 0xFF
    with pytest.raises(RuntimeError):
        decrypt_ajuste(base64.urlsafe_b64encode(bytes(blob)).decode(), "CLAVE", MASTER)


def test_absurd_header_params_rejected_before_kdf():
    # memory_cost far beyond the ceiling: structural ValueError, no KDF run.
    token = encrypt_spec("x", "CLAVE")
    blob = bytearray(base64.urlsafe_b64decode(token))
    blob[10:14] = (2_000_000).to_bytes(4, "big")  # memory_cost field
    with pytest.raises(SettingsCryptoError):
        decrypt_ajuste(base64.urlsafe_b64encode(bytes(blob)).decode(), "CLAVE", MASTER)


def test_unknown_magic_and_legacy_rejected():
    token = encrypt_spec("x", "CLAVE")
    blob = bytearray(base64.urlsafe_b64decode(token))
    blob[0:9] = b"RHODIZAJ9"
    with pytest.raises(SettingsCryptoError):
        decrypt_ajuste(base64.urlsafe_b64encode(bytes(blob)).decode(), "CLAVE", MASTER)
    blob[0:9] = b"RHODIZAJ1"
    with pytest.raises(SettingsCryptoError):
        decrypt_ajuste(base64.urlsafe_b64encode(bytes(blob)).decode(), "CLAVE", MASTER)


def test_garbage_base64_rejected():
    with pytest.raises(SettingsCryptoError):
        decrypt_ajuste("!!!not-base64!!!", "CLAVE", MASTER)
