"""Faithful port of the RHODIZ core's settings cipher (``servidor/ajustes_cifrado.py``).

The phone bridge is a separate process from the core, but Richard's doctrine is
that call settings (Twilio credentials, allowlist, policy toggles) live in the
core's ONE encrypted settings system (``ajustes_sistema``) - so this process
must read that store with the core's own scheme, not a parallel one:

    token  = base64url(blob)
    blob   = MAGIC(9) | fmt(1) | memory_cost(4 BE) | iterations(4 BE) |
             lanes(1) | hash_len(1) | salt_len(1) | salt | nonce(12) | ct+tag
    key    = Argon2id(salt, length=hash_len, iterations, lanes,
                      memory_cost).derive(master_key)
    plain  = AES-256-GCM.decrypt(nonce, ct, aad=clave_ajuste)

Only the current scheme (``RHODIZAJ2``, Argon2id) is supported: every value
this service reads is written by the current core, which only emits AJ2. The
legacy scrypt scheme (``RHODIZAJ1``) is rejected with a clear error instead of
a silent fallback - mirroring the core's own refusal to degrade. Header
parameters are range-checked BEFORE the KDF runs, with the same ceilings the
core uses, so a corrupted token cannot force arbitrary Argon2 memory/CPU.

Decryption only; nothing here writes the core's store. Plaintext exists only
in memory in the calling process, exactly as in the core.
"""
from __future__ import annotations

import base64

MAGIC_ARGON = b"RHODIZAJ2"
MAGIC_LEGACY = b"RHODIZAJ1"
FMT_VERSION = 1
NONCE_BYTES = 12

# Same ceilings as the core (see ajustes_cifrado._validar_parametros_argon).
_MEMORY_COST_MIN = 8
_MEMORY_COST_MAX = 262_144  # KiB = 256 MiB
_ITERATIONS_MAX = 4
_LANES_MAX = 4
_SALT_LEN_MIN = 8
_SALT_LEN_MAX = 64
_HASH_LENS_VALIDOS = (16, 24, 32)


class SettingsCryptoError(ValueError):
    """Structural problem with a settings token (subclass of ValueError)."""


def _validate_params(memory_cost: int, iterations: int, lanes: int,
                     hash_len: int, salt_len: int) -> None:
    if not (_MEMORY_COST_MIN <= memory_cost <= _MEMORY_COST_MAX):
        raise SettingsCryptoError(f"memory_cost out of range in token header: {memory_cost}")
    if not (1 <= iterations <= _ITERATIONS_MAX):
        raise SettingsCryptoError(f"iterations out of range in token header: {iterations}")
    if not (1 <= lanes <= _LANES_MAX):
        raise SettingsCryptoError(f"lanes out of range in token header: {lanes}")
    if hash_len not in _HASH_LENS_VALIDOS:
        raise SettingsCryptoError(f"hash_len not admitted in token header: {hash_len}")
    if not (_SALT_LEN_MIN <= salt_len <= _SALT_LEN_MAX):
        raise SettingsCryptoError(f"salt_len out of range in token header: {salt_len}")


def decrypt_ajuste(token: str, clave_ajuste: str, master_key: str) -> str:
    """Decrypt one ``ajustes_sistema.valor_cifrado`` token for ``clave_ajuste``.

    Mirrors the core's ``descifrar_ajuste`` for the AJ2 scheme: empty token ->
    ``""``; structural problems raise :class:`SettingsCryptoError` (a
    ValueError); an AEAD failure (wrong master key, wrong clave/AAD, tampered
    ciphertext) raises RuntimeError - callers treat both as "unresolvable" and
    fail closed.
    """
    if not token:
        return ""
    try:
        blob = base64.urlsafe_b64decode(token.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise SettingsCryptoError("settings token is not valid base64") from exc
    if blob[:9] == MAGIC_LEGACY:
        raise SettingsCryptoError(
            "legacy RHODIZAJ1 settings token: this reader only supports the "
            "current RHODIZAJ2 scheme (the core re-encrypts legacy values to "
            "AJ2 on read; a phone-settings value still in AJ1 means it was "
            "never read by the current core)")
    magic_len = len(MAGIC_ARGON)
    if len(blob) < magic_len + 12:
        raise SettingsCryptoError("settings token truncated (parameter header incomplete)")
    if blob[:magic_len] != MAGIC_ARGON:
        raise SettingsCryptoError("settings token magic does not match the RHODIZAJ2 scheme")
    pos = magic_len
    fmt_version = blob[pos]
    pos += 1
    if fmt_version != FMT_VERSION:
        raise SettingsCryptoError(f"unknown settings token format version: {fmt_version}")
    memory_cost = int.from_bytes(blob[pos:pos + 4], "big")
    pos += 4
    iterations = int.from_bytes(blob[pos:pos + 4], "big")
    pos += 4
    lanes = blob[pos]
    pos += 1
    hash_len = blob[pos]
    pos += 1
    salt_len = blob[pos]
    pos += 1
    _validate_params(memory_cost, iterations, lanes, hash_len, salt_len)
    if len(blob) < pos + salt_len + NONCE_BYTES:
        raise SettingsCryptoError("settings token truncated (salt/nonce incomplete)")
    salt = blob[pos:pos + salt_len]
    pos += salt_len
    nonce = blob[pos:pos + NONCE_BYTES]
    pos += NONCE_BYTES
    ciphertext = blob[pos:]
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

    try:
        key = Argon2id(salt=salt, length=hash_len, iterations=iterations,
                       lanes=lanes, memory_cost=memory_cost).derive(
                           master_key.encode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - KDF backend failure, normalised
        raise SettingsCryptoError(
            "could not derive the Argon2id key from the token header") from exc
    try:
        plain = AESGCM(key).decrypt(nonce, ciphertext, clave_ajuste.encode("utf-8"))
    except InvalidTag as exc:
        raise RuntimeError(
            "could not decrypt a settings value (wrong master key, wrong "
            "setting key, or tampered token)") from exc
    return plain.decode("utf-8")
