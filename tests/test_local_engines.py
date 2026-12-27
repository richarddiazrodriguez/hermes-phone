"""Tests for the local engines: the chat/completions resident client (against a
local SSE stub - no hub, no network beyond loopback) and the mode/settings
changes that let web mode run without an OpenAI key when the engine is local.
"""
from __future__ import annotations

import asyncio
import json

from hermes_phone import mode as modemod
from hermes_phone.bridge import realtime as rt
from hermes_phone.bridge.local_engines import (ChatCompletionsResident,
                                               ResidentText, ResidentToolCall)
from hermes_phone.bridge.settings import BridgeSettings

SSE_BODY = (
    'data: {"choices":[{"delta":{"content":"Hola "}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"mundo."}}]}\n\n'
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
    '{"name":"ask_user","arguments":"{\\"question\\": \\"¿Cu"}}]}}]}\n\n'
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
    '{"arguments":"\\u00e1l?\\"}"}}]}}]}\n\n'
    "data: [DONE]\n\n"
)


async def _serve_once(captured: dict):
    """Minimal one-shot HTTP server: captures the request, replies with SSE_BODY."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        head = await reader.readuntil(b"\r\n\r\n")
        length = 0
        for line in head.decode("latin1").split("\r\n"):
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1])
        body = await reader.readexactly(length) if length else b""
        captured["body"] = json.loads(body)
        payload = SSE_BODY.encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     b"Content-Length: " + str(len(payload)).encode()
                     + b"\r\nConnection: close\r\n\r\n" + payload)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def test_resident_streams_text_and_assembles_fragmented_tool_call():
    captured: dict = {}
    server, port = await _serve_once(captured)
    try:
        resident = ChatCompletionsResident(base_url=f"http://127.0.0.1:{port}",
                                           model="resident-x")
        events = [ev async for ev in resident.turn(
            instructions="You are the resident.", history=[{"role": "user",
                                                            "content": "Hola"}],
            tools=rt.TOOLS, tool_choice="auto")]
    finally:
        server.close()
    texts = [e.text for e in events if isinstance(e, ResidentText)]
    calls = [e for e in events if isinstance(e, ResidentToolCall)]
    assert "".join(texts) == "Hola mundo."
    assert len(calls) == 1 and calls[0].name == "ask_user"
    assert calls[0].arguments == {"question": "¿Cuál?"}
    body = captured["body"]
    assert body["stream"] is True and body["model"] == "resident-x"
    assert body["messages"][0] == {"role": "system", "content": "You are the resident."}
    assert body["messages"][1] == {"role": "user", "content": "Hola"}
    tool = body["tools"][0]
    assert tool["type"] == "function" and tool["function"]["name"] == "ask_user"
    assert "parameters" in tool["function"]


async def test_resident_tool_choice_none_sends_no_tools():
    captured: dict = {}
    server, port = await _serve_once(captured)
    try:
        resident = ChatCompletionsResident(base_url=f"http://127.0.0.1:{port}")
        _ = [ev async for ev in resident.turn(instructions="i", history=[],
                                              tools=rt.TOOLS, tool_choice="none")]
    finally:
        server.close()
    assert "tools" not in captured["body"]
    assert "chat_template_kwargs" not in captured["body"]  # default: untouched


async def test_resident_disable_thinking_sends_template_kwargs():
    captured: dict = {}
    server, port = await _serve_once(captured)
    try:
        resident = ChatCompletionsResident(base_url=f"http://127.0.0.1:{port}",
                                           disable_thinking=True)
        _ = [ev async for ev in resident.turn(instructions="i", history=[],
                                              tools=rt.TOOLS, tool_choice="none")]
    finally:
        server.close()
    assert captured["body"]["chat_template_kwargs"] == {"enable_thinking": False}


# ---- mode / settings -------------------------------------------------------------
def test_mode_web_local_needs_core_url_not_openai_key():
    env = {"HERMES_PHONE_MODE": "web", "HERMES_PHONE_ENGINE": "local",
           "PUBLIC_BASE_URL": "https://bridge.example.test"}
    chosen = modemod.resolve(env)
    assert chosen.name == modemod.WEB
    assert chosen.missing == ["HERMES_PHONE_LOCAL_CORE_URL"]
    env["HERMES_PHONE_LOCAL_CORE_URL"] = "http://127.0.0.1:8000"
    assert modemod.resolve(env).missing == []


def test_mode_web_upstream_still_needs_openai_key():
    chosen = modemod.resolve({"HERMES_PHONE_MODE": "web",
                              "PUBLIC_BASE_URL": "https://bridge.example.test"})
    assert chosen.missing == ["OPENAI_API_KEY"]


def test_settings_missing_env_local_web():
    s = BridgeSettings(engine="local", public_base_url="https://bridge.example.test",
                       local_core_url="http://127.0.0.1:8000",
                       environ={"HERMES_PHONE_MODE": "web"})
    assert s.missing_env() == []
    s2 = BridgeSettings(engine="local", public_base_url="https://bridge.example.test",
                        environ={"HERMES_PHONE_MODE": "web"})
    assert s2.missing_env() == ["HERMES_PHONE_LOCAL_CORE_URL"]


def test_settings_missing_env_local_twilio_has_no_openai_key():
    s = BridgeSettings(engine="local", public_base_url="https://bridge.example.test",
                       local_core_url="http://127.0.0.1:8000",
                       twilio_account_sid="AC", twilio_auth_token="t",
                       twilio_from_number="+15555550100", environ={})
    assert s.missing_env() == []


def test_settings_from_env_reads_local_engine():
    s = BridgeSettings.from_env({"HERMES_PHONE_ENGINE": "local",
                                 "HERMES_PHONE_LOCAL_CORE_URL": "http://127.0.0.1:9000/",
                                 "HERMES_PHONE_LOCAL_MODEL": "qwen-resident"})
    assert s.engine == "local"
    assert s.local_core_url == "http://127.0.0.1:9000"
    assert s.local_model == "qwen-resident"
