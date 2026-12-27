"""``python -m hermes_phone.bridge.local_main``: serve the bridge with the LOCAL
voice engine (RHODIZ stack) instead of OpenAI Realtime.

Mirrors ``__main__`` but injects ``connect_local`` into ``create_app``. The
engine bundle comes from settings (``bundle_from_settings``): it fails closed
when the resident's core URL is unset, and refuses simulated ASR/TTS unless
the operator explicitly enables the phase-1 lab switch.
"""
from __future__ import annotations

import sys

from .app import create_app
from .local_realtime import connect_local
from .settings import BridgeSettings


def main() -> int:
    import uvicorn

    settings = BridgeSettings.from_env()
    missing = settings.missing_env()
    if missing:
        print("hermes-phone bridge (local engine): WARNING missing env (calls will "
              "be refused): " + ", ".join(missing), file=sys.stderr, flush=True)
    uvicorn.run(create_app(settings, realtime_connect=connect_local),
                host=settings.host, port=settings.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
