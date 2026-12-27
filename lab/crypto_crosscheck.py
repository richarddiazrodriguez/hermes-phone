#!/usr/bin/env python3
"""Cross-check: the core's own cifrar_ajuste -> this fork's RHODIZAJ2 port.

Run on the HUB HOST (fork venv), after printing a probe token from inside
the core container with the core's own code:

    docker exec rhodiz-ia-os-api python -c \
      "from servidor.ajustes_cifrado import cifrar_ajuste; \
       print(cifrar_ajuste('valor-de-sonda-123', 'RHODIZ_SONDA_FASE2'))"

This script decrypts that token with hermes_phone.bridge.settings_crypto,
using the master key read from the core's custody .env (in memory only).
Exit 0 iff the plaintext round-trips exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hermes_phone.bridge.core_settings import master_key_from_env_file  # noqa: E402
from hermes_phone.bridge.settings_crypto import decrypt_ajuste  # noqa: E402

EXPECTED = "valor-de-sonda-123"
CLAVE = "RHODIZ_SONDA_FASE2"


def main() -> int:
    token_file, env_file = sys.argv[1], sys.argv[2]
    token = Path(token_file).read_text(encoding="utf-8").strip()
    master = master_key_from_env_file(env_file)
    if not master:
        print("MASTER KEY NOT FOUND")
        return 1
    got = decrypt_ajuste(token, CLAVE, master)
    print("decrypted matches core-encrypted probe:", got == EXPECTED)
    return 0 if got == EXPECTED else 1


if __name__ == "__main__":
    raise SystemExit(main())
