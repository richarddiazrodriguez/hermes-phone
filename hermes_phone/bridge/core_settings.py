"""Resolve the phone bridge's secrets and policy from the RHODIZ core settings.

Doctrine (Richard, 2026-11-16): call credentials, the allowlist and the policy
toggles live in the core's encrypted settings system (``ajustes_sistema``,
governed from the RHODIZ IA web admin) - never in plaintext files, never
hardcoded. This module is the bridge's read path against that system, shaped
like the core's own read-only deployment reader
(``servidor/consulta_ajuste_efectivo.py``): the SQLite store is opened
read-only with ``query_only``, each value is decrypted in memory with the
house scheme (see ``settings_crypto.py``), and resolution is
**DB (encrypted) > declared default** - the process environment is never
consulted for a mapped name, mirroring the catalog's ``permite_env: False``.

The master key is the house's one key: it is read at resolve time from the
operator's existing custody file (the same ``.env`` the core container itself
consumes), taking only the ``RHODIZ_MASTER_KEY`` line, in memory, never
logged and never copied anywhere. If the DB, a row, the key or decryption is
unavailable, the mapped name resolves to its (safe) default and the failure is
recorded by NAME - the bridge fails closed, exactly like the plugin does with
missing env.

Key map (plugin-facing name -> core settings key, catalog category
``llamadas``):

    TWILIO_ACCOUNT_SID          RHODIZ_LLAMADAS_TWILIO_ACCOUNT_SID   (secret)
    TWILIO_AUTH_TOKEN           RHODIZ_LLAMADAS_TWILIO_AUTH_TOKEN    (secret)
    TWILIO_FROM_NUMBER          RHODIZ_LLAMADAS_TWILIO_FROM_NUMBER   (secret)
    PUBLIC_BASE_URL             RHODIZ_LLAMADAS_PUBLIC_BASE_URL
    HERMES_PHONE_TEST_ALLOWLIST RHODIZ_LLAMADAS_ALLOWLIST
    HERMES_PHONE_STORE_TRANSCRIPTS  RHODIZ_LLAMADAS_TRANSCRIPCIONES (bool)

``HERMES_PHONE_ALLOW_ALL`` is deliberately NOT mapped and never injected:
the developer opt-out of the allowlist stays a manual, local act.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from urllib.parse import quote

from .settings_crypto import decrypt_ajuste

log = logging.getLogger(__name__)

KEY_MAP: dict[str, str] = {
    "TWILIO_ACCOUNT_SID": "RHODIZ_LLAMADAS_TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN": "RHODIZ_LLAMADAS_TWILIO_AUTH_TOKEN",
    "TWILIO_FROM_NUMBER": "RHODIZ_LLAMADAS_TWILIO_FROM_NUMBER",
    "PUBLIC_BASE_URL": "RHODIZ_LLAMADAS_PUBLIC_BASE_URL",
    "HERMES_PHONE_TEST_ALLOWLIST": "RHODIZ_LLAMADAS_ALLOWLIST",
    "HERMES_PHONE_STORE_TRANSCRIPTS": "RHODIZ_LLAMADAS_TRANSCRIPCIONES",
}
# Plugin-facing names whose core value is a house-style boolean; the plugin
# consumes "1"/"0" (settings.from_env parses store_transcripts from text).
_BOOL_KEYS = {"HERMES_PHONE_STORE_TRANSCRIPTS"}
_TRUE = frozenset({"1", "true", "yes", "si", "sí", "on"})

# Declared defaults: identical in spirit to the core catalog's - empty means
# "not configured" (fail closed) for credentials/allowlist/URL; transcripts
# default ON (the proposal Richard approved), matching BridgeSettings' own
# default when the env var is absent.
DEFAULTS: dict[str, str] = {
    "TWILIO_ACCOUNT_SID": "",
    "TWILIO_AUTH_TOKEN": "",
    "TWILIO_FROM_NUMBER": "",
    "PUBLIC_BASE_URL": "",
    "HERMES_PHONE_TEST_ALLOWLIST": "",
    "HERMES_PHONE_STORE_TRANSCRIPTS": "1",  # normalised plugin form of "true"
}


def master_key_from_env_file(path: str | Path) -> str:
    """Read ONLY the ``RHODIZ_MASTER_KEY`` line from the core's custody file.

    The value is returned to the caller's memory and never logged. A missing
    file or line yields ``""`` (resolution then fails closed per key).
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("RHODIZ_MASTER_KEY="):
            value = line.split("=", 1)[1].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value
    return ""


class CoreSettingsResolver:
    """Read-only resolver over the core's ``ajustes_sistema`` store."""

    def __init__(self, db_path: str, master_key_provider: Callable[[], str]) -> None:
        self.db_path = db_path
        self._master_key_provider = master_key_provider
        self.last_errors: dict[str, str] = {}  # plugin-facing name -> failure kind
        self.last_present: set[str] = set()  # names with a non-default DB value

    def _read_row(self, clave: str) -> str | None:
        ruta = Path(self.db_path)
        if not ruta.is_file():
            raise FileNotFoundError(self.db_path)
        uri = f"file:{quote(str(ruta.resolve()), safe='/:')}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.execute("PRAGMA query_only=ON")
            row = db.execute(
                "SELECT valor_cifrado FROM ajustes_sistema WHERE clave=? LIMIT 1",
                (clave,),
            ).fetchone()
        return None if row is None else str(row[0])

    def resolve_all(self) -> dict[str, str]:
        """Resolve every mapped name. Never raises: failures land in defaults
        and in ``last_errors`` (by name and failure kind, never values)."""
        out: dict[str, str] = {}
        self.last_errors = {}
        self.last_present = set()
        master_key = ""
        try:
            master_key = self._master_key_provider() or ""
        except Exception:  # noqa: BLE001
            master_key = ""
        for name, clave in KEY_MAP.items():
            default = DEFAULTS[name]
            try:
                token = self._read_row(clave)
                if token is None:
                    out[name] = default
                    continue
                if not master_key:
                    self.last_errors[name] = "master_key_unavailable"
                    out[name] = default
                    continue
                value = decrypt_ajuste(token, clave, master_key)
            except FileNotFoundError:
                self.last_errors[name] = "settings_db_missing"
                out[name] = default
                continue
            except Exception as exc:  # noqa: BLE001 - decrypt/DB failure: fail closed
                self.last_errors[name] = type(exc).__name__
                out[name] = default
                continue
            if name in _BOOL_KEYS:
                value = "1" if value.strip().lower() in _TRUE else "0"
            out[name] = value
            if value != default:
                self.last_present.add(name)
        return out


class ResolvingEnviron(Mapping[str, str]):
    """os.environ overlaid with core-settings values for the mapped names.

    Passed to ``BridgeSettings.from_env`` in place of the raw environment:
    non-secret pointers (paths, ports, URLs of local services) keep coming
    from the process environment; every mapped name (the Twilio trio,
    PUBLIC_BASE_URL, the allowlist, the transcripts toggle) comes ONLY from
    the encrypted settings store, even if the process environment happens to
    carry a same-named variable - the store wins, the env is not consulted,
    mirroring ``permite_env: False`` in the core catalog.
    """

    def __init__(self, base: Mapping[str, str], resolver: CoreSettingsResolver) -> None:
        self.base = dict(base)
        self.resolver = resolver
        self._resolved: dict[str, str] = {}
        self.refresh()

    def refresh(self) -> dict[str, str]:
        """Re-resolve from the store; returns the new snapshot. Atomic swap."""
        self._resolved = self.resolver.resolve_all()
        return self._resolved

    @property
    def resolved(self) -> dict[str, str]:
        return self._resolved

    def __getitem__(self, key: str) -> str:
        if key in KEY_MAP:
            return self._resolved.get(key, DEFAULTS[key])
        return self.base[key]

    def __iter__(self) -> Iterator[str]:
        yield from {*self.base, *KEY_MAP}

    def __len__(self) -> int:
        return len({*self.base, *KEY_MAP})
