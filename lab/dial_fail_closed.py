#!/usr/bin/env python3
"""Fail-closed dial probe for the RHODIZ deployment (no PSTN, ever).

Builds the bridge settings EXACTLY as the production entrypoint does -
process env pointers + the core's encrypted settings store - and then asks
the plugin's own TwilioDialer to place two calls:

1. to Richard's number (allowlisted): must die at "not configured: missing
   TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, PUBLIC_BASE_URL"
   while the store carries no credentials;
2. to a number outside the allowlist: must die at the allowlist check.

Both refusals happen inside place_call BEFORE any Twilio client exists, so
this probe cannot dial anything. Exit 0 iff both refusals are the expected
ones and the developer allowlist bypass is absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hermes_phone.bridge.rhodiz_main import build_settings  # noqa: E402
from hermes_phone.dialer import TwilioDialer  # noqa: E402

RICHARD = "+18326612419"
OUTSIDER = "+15550001111"


def main() -> int:
    settings, resolving = build_settings()
    env = dict(settings.environ)
    report = {
        "resolver_active": resolving is not None,
        "missing_env": settings.missing_env(),
        "allow_all_bypass_present": env.get("HERMES_PHONE_ALLOW_ALL") == "1",
        "probes": [],
    }
    dialer = TwilioDialer(env)
    call = {"id": "fail-closed-probe", "number": RICHARD,
            "brief": {"limits": {"max_duration_s": 60}}}
    r1 = dialer.place_call(call, {})
    report["probes"].append({"to": "richard (allowlisted)", "ok": r1.ok,
                             "error": r1.error})
    call2 = dict(call, number=OUTSIDER)
    r2 = dialer.place_call(call2, {})
    report["probes"].append({"to": "outsider (not allowlisted)", "ok": r2.ok,
                             "error": r2.error})
    ok = (
        not report["allow_all_bypass_present"]
        and not r1.ok and "not configured" in (r1.error or "")
        and not r2.ok and "allowlist" in (r2.error or "")
    )
    report["verdict_fail_closed"] = ok
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
