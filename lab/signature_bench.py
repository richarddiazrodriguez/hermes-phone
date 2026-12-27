#!/usr/bin/env python3
"""Twilio signature bench for the deployed bridge build (no PSTN).

Serves the REAL bridge app on loopback with scratch lab settings (a lab auth
token and a fictional public base URL - the same construction the production
unit will have once Richard's values land in the core settings store), then
POSTs the /twiml webhook three ways:

1. no X-Twilio-Signature header        -> must be 403
2. a garbage signature                 -> must be 403
3. a valid signature over the public URL (as Twilio computes it through the
   tunnel)                              -> must be 200 with TwiML <Stream>

Exit 0 iff all three behave. The lab token exists only in this process.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from bridge_support import FakeTwilio  # noqa: E402
from conftest import FakeCtx, approve, prepare  # noqa: E402
from twilio.request_validator import RequestValidator  # noqa: E402

from hermes_phone import tools  # noqa: E402
from hermes_phone.bridge import create_app  # noqa: E402
from hermes_phone.bridge.settings import BridgeSettings  # noqa: E402
from hermes_phone.store import Store  # noqa: E402

LAB_TOKEN = "lab-scratch-token-not-a-real-secret"
PUBLIC = "https://phone.example.test"
PORT = 18767


def main() -> int:
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="hermes-phone-sigbench-"))
    store = Store(path=tmp / "bench.db")
    ctx = FakeCtx(config={"user_name": "Winch"})
    tools.configure(ctx=ctx, store=store, dialer=tools.NullDialer(),
                    environ={"HERMES_PHONE_TEST_ALLOWLIST": "+12125550123"})
    settings = BridgeSettings(
        public_base_url=PUBLIC, twilio_auth_token=LAB_TOKEN,
        twilio_account_sid="AClab", twilio_from_number="+15555550100",
        environ={"HERMES_PHONE_TEST_ALLOWLIST": "+12125550123"})
    app = create_app(settings, store=store, twilio_client=FakeTwilio(),
                     clock=time.time)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT,
                                           log_level="error"))
    thread = threading.Thread(target=asyncio.run, args=(server.serve(),),
                              daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)

    cid = prepare({})["call_id"]
    approve(None, cid)
    res = json.loads(tools.phone_call({"call_id": cid}))
    assert res.get("state") == "dialing", res
    params = {"CallSid": "CA" + "3" * 32}
    body = urlencode(params)
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    url = f"http://127.0.0.1:{PORT}/twiml/{cid}"
    out: dict = {}
    r = httpx.post(url, content=body, headers=headers, trust_env=False)
    out["no_signature"] = r.status_code
    r = httpx.post(url, content=body,
                   headers={**headers, "X-Twilio-Signature": "basura=="},
                   trust_env=False)
    out["garbage_signature"] = r.status_code
    sig = RequestValidator(LAB_TOKEN).compute_signature(f"{PUBLIC}/twiml/{cid}",
                                                        params)
    r = httpx.post(url, content=body,
                   headers={**headers, "X-Twilio-Signature": sig},
                   trust_env=False)
    out["valid_signature"] = r.status_code
    out["valid_has_stream"] = "<Stream" in r.text
    out["valid_has_token"] = bool(re.search(r'name="token" value="[^"]+"', r.text))
    server.should_exit = True
    out["verdict"] = (out["no_signature"] == 403
                      and out["garbage_signature"] == 403
                      and out["valid_signature"] == 200
                      and out["valid_has_stream"] and out["valid_has_token"])
    print(json.dumps(out, indent=2))
    return 0 if out["verdict"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
