"""터널 모드 검사: 터널 프로그램이 이 PC 안에서 전달한 요청을 '다른 기기'로 판정하는지 (모델·터널 프로그램 없이 돈다).

터널 프로그램(cloudflared 등)은 이 PC에서 서버로 접속하므로 접속 주소는 127.0.0.1이다. 시험은 그 모양을 그대로 만든다:
접속 주소 127.0.0.1 + Host 머리글이 공개 주소 + 전달 머리글(X-Forwarded-For, CF-Connecting-IP).

    py -3.11 -B -m pytest server/tests -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ward_relay as R  # noqa: E402

PUBLIC = "https://calm-river-12.trycloudflare.com"
PUBLIC_HOST = "calm-river-12.trycloudflare.com"
TUNNEL_HEADERS = {"x-forwarded-for": "203.0.113.7", "cf-connecting-ip": "203.0.113.7", "x-forwarded-proto": "https"}
LOOPBACK = ("127.0.0.1", 50123)
# 시험 클라이언트는 WebSocket 주소를 따로 주지 않으면 Host를 'testserver'로 보낸다. 실제 모양대로 주소를 모두 적는다.
WS_LOCAL = f"ws://127.0.0.1:8000{R.WS_PATH}"
WS_PUBLIC = f"wss://{PUBLIC_HOST}{R.WS_PATH}"


def make_app(tunnel: bool = True, lan: bool = False, clock: Any = None) -> tuple[FastAPI, dict[str, Any]]:
    """실제 판정 함수(local_request)를 쓰는 시험용 앱."""
    app = FastAPI()

    @app.get("/api/secret")
    def secret() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/page")
    def page() -> dict[str, bool]:
        return {"ok": True}

    kwargs: dict[str, Any] = {"clock": clock} if clock else {}
    relay = R.install(app, port=8000, lan=lan, tunnel=tunnel, addresses=lambda: ["192.168.0.10"], **kwargs)
    return app, relay


def local_client(app: FastAPI) -> TestClient:
    """이 PC의 브라우저·도구: 접속 주소 127.0.0.1, Host 127.0.0.1:8000."""
    return TestClient(app, base_url="http://127.0.0.1:8000", client=LOOPBACK)


def tunnel_client(app: FastAPI) -> TestClient:
    """터널로 들어온 요청: 접속 주소는 127.0.0.1이지만 Host는 공개 주소이고 전달 머리글이 붙는다."""
    return TestClient(app, base_url=PUBLIC, client=LOOPBACK, headers=TUNNEL_HEADERS)


@pytest.mark.parametrize(("client", "headers", "expected"), [
    ("127.0.0.1", {"host": "127.0.0.1:8000"}, True),
    ("127.0.0.1", {"host": "localhost:5183"}, True),
    ("::1", {"host": "[::1]:8000"}, True),
    ("127.0.0.1", {"host": PUBLIC_HOST}, False),
    ("127.0.0.1", {"host": "127.0.0.1:8000", "x-forwarded-for": "203.0.113.7"}, False),
    ("127.0.0.1", {"host": "127.0.0.1:8000", "cf-connecting-ip": "203.0.113.7"}, False),
    ("127.0.0.1", {"host": "localhost:8000", "x-forwarded-host": PUBLIC_HOST}, False),
    ("127.0.0.1", {"host": "localhost:8000", "forwarded": "for=203.0.113.7"}, False),
    ("127.0.0.1", {"host": "127.0.0.1.evil.example"}, False),
    ("127.0.0.1", {"host": "evil.example:8000"}, False),
    ("127.0.0.1", {}, False),
    ("192.168.0.20", {"host": "127.0.0.1:8000"}, False),
    ("192.168.0.20", {"host": "192.168.0.10:8000"}, False),
    (None, {"host": "127.0.0.1:8000"}, False),
])
def test_local_request(client: str | None, headers: dict[str, str], expected: bool) -> None:
    assert R.local_request(client, headers) is expected


def test_host_name() -> None:
    assert R.host_name("Example.com:8000") == "example.com"
    assert R.host_name("127.0.0.1") == "127.0.0.1"
    assert R.host_name("[::1]:8000") == "[::1]"
    assert R.host_name("") is None and R.host_name(None) is None and R.host_name("[::1") is None


def test_long_code_for_tunnel() -> None:
    code = R.new_code(long=True)
    assert len(code) == 24 and code.isalnum()
    _, relay = make_app(tunnel=True)
    assert len(relay["code"]) == 24, "터널 모드는 긴 접속 코드를 쓴다"
    _, plain = make_app(tunnel=False, lan=True)
    assert len(plain["code"]) == 6


def test_failure_gate_locks_after_many_wrong_codes() -> None:
    now = [1000.0]
    gate = R.FailureGate(lambda: now[0])
    for _ in range(R.MAX_CODE_FAILURES - 1):
        gate.fail()
    assert not gate.locked()
    gate.fail()
    assert gate.locked()
    now[0] += R.CODE_LOCK_SEC + 1
    assert not gate.locked()
    # 띄엄띄엄 틀린 것은 쌓이지 않는다.
    for _ in range(R.MAX_CODE_FAILURES * 2):
        now[0] += R.CODE_FAILURE_WINDOW_SEC / 2
        gate.fail()
    assert not gate.locked()


def test_find_tunnel_url() -> None:
    assert R.find_tunnel_url("2026-12-01T08:00:00Z INF |  https://Calm-River-12.trycloudflare.com   |") == PUBLIC
    assert R.find_tunnel_url("INF Starting tunnel") is None
    assert R.find_tunnel_url(None) is None


def test_set_public_url_and_nurse_links() -> None:
    app, relay = make_app(tunnel=True, lan=True)
    assert relay["set_public_url"]("ftp://x") is None
    assert relay["set_public_url"]("https://user:pw@x.example") is None
    assert relay["set_public_url"]("not a url") is None
    assert relay["set_public_url"](PUBLIC + "/some/path?x=1") == PUBLIC
    assert relay["set_public_url"](PUBLIC) == PUBLIC
    code = relay["code"]
    assert relay["nurse_urls"]() == [f"{PUBLIC}/?relay_code={code}#nurse", f"http://192.168.0.10:8000/?relay_code={code}#nurse"]
    info = local_client(app).get(R.INFO_PATH).json()
    assert info["tunnel"] is True and info["same_origin"] is False and info["code_required"] is False
    assert info["nurse_urls"][0] == f"{PUBLIC}/?relay_code={code}#nurse"
    assert info["nurse_path"] == f"/?relay_code={code}#nurse"


def test_request_through_tunnel_is_remote_even_though_it_comes_from_loopback() -> None:
    app, relay = make_app(tunnel=True)
    relay["set_public_url"](PUBLIC)
    local, remote = local_client(app), tunnel_client(app)
    assert local.get("/api/secret").status_code == 200
    assert remote.get("/api/secret").status_code == 403, "인식·등록 API는 터널로 쓸 수 없다"
    assert remote.get("/page").status_code == 200, "화면 파일은 받을 수 있다"
    info = remote.get(R.INFO_PATH)
    body = info.json()
    assert body["code_required"] is True and body["same_origin"] is True
    assert "nurse_urls" not in body and "nurse_path" not in body and relay["code"] not in info.text
    # 전달 머리글만 있고 Host가 로컬처럼 보여도(터널이 Host를 바꿔 보내는 설정), Host만 공개 주소여도 다른 기기다.
    rewritten = TestClient(app, base_url="http://127.0.0.1:8000", client=LOOPBACK, headers=TUNNEL_HEADERS)
    assert rewritten.get("/api/secret").status_code == 403
    host_only = TestClient(app, base_url=PUBLIC, client=LOOPBACK)
    assert host_only.get("/api/secret").status_code == 403


def test_nurse_through_tunnel_needs_the_long_code_and_cannot_be_a_patient_screen() -> None:
    app, relay = make_app(tunnel=True)
    relay["set_public_url"](PUBLIC)
    code = relay["code"]
    origin = {"origin": PUBLIC}
    with tunnel_client(app) as remote:
        for query, headers in (("role=nurse", origin), ("role=nurse&code=123456", origin), (f"role=ward&code={code}", origin),
                               (f"role=nurse&code={code}", {"origin": "https://evil.example"})):
            with pytest.raises(WebSocketDisconnect):
                with remote.websocket_connect(f"{WS_PUBLIC}?{query}", headers=headers):
                    pass
        with remote.websocket_connect(f"{WS_PUBLIC}?role=nurse&code={code}", headers=origin) as nurse:
            assert json.loads(nurse.receive_text()) == {"relay": "presence", "version": 1, "ward": 0, "nurse": 1}
            nurse.send_text(json.dumps({"app": R.WARD_APP_ID, "v": 1, "type": "SWITCH_PRESS", "from": "nurse"}))


def test_patient_on_this_pc_and_nurse_through_tunnel_exchange_messages() -> None:
    app, relay = make_app(tunnel=True)
    relay["set_public_url"](PUBLIC)
    with TestClient(app, base_url="http://127.0.0.1:8000", client=LOOPBACK) as client:
        with client.websocket_connect(f"{WS_LOCAL}?role=ward", headers={"origin": "http://127.0.0.1:5183"}) as ward:
            ward.receive_text()
            remote_headers = {**TUNNEL_HEADERS, "origin": PUBLIC}
            with client.websocket_connect(f"{WS_PUBLIC}?role=nurse&code={relay['code']}", headers=remote_headers) as nurse:
                assert json.loads(nurse.receive_text()) == {"relay": "presence", "version": 1, "ward": 1, "nurse": 1}
                ward.receive_text()
                card = json.dumps({"app": R.WARD_APP_ID, "v": 1, "type": "CARD_UPSERT", "from": "ward", "card": {"id": "w-1"}})
                ward.send_text(card)
                assert nurse.receive_text() == card
                reply = json.dumps({"app": R.WARD_APP_ID, "v": 1, "type": "CARD_REPLY", "from": "nurse", "cardIds": ["w-1"],
                                    "replyId": "coming"})
                # 터널로 온 간호사 화면의 스위치 입력은 버려지고, 답장은 간다.
                nurse.send_text(json.dumps({"app": R.WARD_APP_ID, "v": 1, "type": "SWITCH_PRESS", "from": "nurse"}))
                nurse.send_text(reply)
                assert ward.receive_text() == reply


def test_origin_may_be_the_known_public_host_when_the_tunnel_rewrites_host() -> None:
    app, relay = make_app(tunnel=True)
    code = relay["code"]
    rewritten = {**TUNNEL_HEADERS, "origin": PUBLIC}  # Host는 127.0.0.1:8000 그대로 (터널이 Host를 바꿔 보내는 설정)
    with TestClient(app, base_url="http://127.0.0.1:8000", client=LOOPBACK) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"{WS_LOCAL}?role=nurse&code={code}", headers=rewritten):
                pass
        relay["set_public_url"](PUBLIC)
        with client.websocket_connect(f"{WS_LOCAL}?role=nurse&code={code}", headers=rewritten) as nurse:
            assert json.loads(nurse.receive_text())["nurse"] == 1


def test_remote_is_locked_out_after_many_wrong_codes_but_this_pc_is_not() -> None:
    now = [5000.0]
    app, relay = make_app(tunnel=True, clock=lambda: now[0])
    relay["set_public_url"](PUBLIC)
    good = f"{WS_PUBLIC}?role=nurse&code={relay['code']}"
    with tunnel_client(app) as remote:
        for _ in range(R.MAX_CODE_FAILURES):
            with pytest.raises(WebSocketDisconnect):
                with remote.websocket_connect(f"{WS_PUBLIC}?role=nurse&code=wrong", headers={"origin": PUBLIC}):
                    pass
        with pytest.raises(WebSocketDisconnect):
            with remote.websocket_connect(good, headers={"origin": PUBLIC}):
                pass  # 맞는 코드여도 잠긴 동안에는 받지 않는다
        with local_client(app) as local:
            with local.websocket_connect(f"{WS_LOCAL}?role=ward", headers={"origin": "http://127.0.0.1:5183"}) as ward:
                assert json.loads(ward.receive_text())["ward"] == 1, "이 PC의 화면은 잠기지 않는다"
        now[0] += R.CODE_LOCK_SEC + 1
        with remote.websocket_connect(good, headers={"origin": PUBLIC}) as nurse:
            assert json.loads(nurse.receive_text())["nurse"] == 1


def test_tunnel_off_refuses_forwarded_requests() -> None:
    app, relay = make_app(tunnel=False, lan=False)
    with tunnel_client(app) as remote:
        assert remote.get("/api/secret").status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with remote.websocket_connect(f"{WS_PUBLIC}?role=nurse&code={relay['code']}", headers={"origin": PUBLIC}):
                pass
