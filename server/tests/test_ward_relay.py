"""ward_relay.py 검사 (원본 프로젝트·모델 없이 돈다).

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

CODE = "123456"
LOCAL_ORIGIN = {"origin": "http://127.0.0.1:5183"}
SAME_ORIGIN = {"origin": "http://testserver"}


def msg(kind: str, sender: str, **body: Any) -> str:
    """화면이 보내는 메시지 모양."""
    return json.dumps({"app": R.WARD_APP_ID, "v": 1, "type": kind, "from": sender, "at": 1, "mid": f"{kind}-1", **body})


def make_client(local: bool, lan: bool = True) -> TestClient:
    """시험용 앱. local=True면 시험 클라이언트를 '이 PC'로, False면 '다른 기기'로 본다.

    WebSocket을 둘 이상 여는 시험은 `with make_client(...) as client:`로 쓴다(연결들이 한 실행 흐름을 함께 쓰게).
    """
    app = FastAPI()

    @app.get("/api/secret")
    def secret() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/page")
    def post_page() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/page")
    def page() -> dict[str, bool]:
        return {"ok": True}

    R.install(app, port=8000, lan=lan, code=CODE, is_local=lambda host, headers: local, addresses=lambda: ["192.168.0.10"])
    return TestClient(app)


def test_is_loopback() -> None:
    assert R.is_loopback("127.0.0.1") and R.is_loopback("127.5.5.5") and R.is_loopback("::1")
    assert not R.is_loopback("192.168.0.10") and not R.is_loopback("testclient") and not R.is_loopback(None)


def test_new_code_is_six_digits() -> None:
    codes = {R.new_code() for _ in range(50)}
    assert all(len(c) == 6 and c.isdigit() for c in codes) and len(codes) > 1


@pytest.mark.parametrize(("text", "role", "remote", "expected"), [
    (msg("CARD_UPSERT", "ward", card={}), "ward", False, None),
    (msg("ROOM_STATE", "ward"), "ward", False, None),
    (msg("CARD_ACK", "nurse", cardIds=["a"]), "nurse", True, None),
    (msg("CARD_REPLY", "nurse", cardIds=["a"], replyId="coming"), "nurse", True, None),
    (msg("HELLO", "nurse"), "nurse", True, None),
    (msg("SWITCH_PRESS", "nurse"), "nurse", False, None),
    (msg("SWITCH_PRESS", "nurse"), "nurse", True, "local_only"),
    (msg("CARD_UPSERT", "ward", card={}), "nurse", False, "wrong_sender"),
    (msg("CARD_UPSERT", "nurse", card={}), "nurse", False, "type_not_allowed"),
    (msg("CARD_ACK", "ward", cardIds=["a"]), "ward", False, "type_not_allowed"),
    ("not json", "ward", False, "not_json"),
    ("[1, 2]", "ward", False, "not_object"),
    (json.dumps({"app": "other", "v": 1, "type": "HELLO", "from": "nurse"}), "nurse", False, "other_app"),
    (json.dumps({"app": R.WARD_APP_ID, "v": 2, "type": "HELLO", "from": "nurse"}), "nurse", False, "other_app"),
])
def test_check_message(text: str, role: str, remote: bool, expected: str | None) -> None:
    assert R.check_message(text, role, remote) == expected


def test_check_message_too_large() -> None:
    assert R.check_message(msg("HELLO", "nurse", pad="x" * (R.MAX_MESSAGE_BYTES + 1)), "nurse", False) == "too_large"


@pytest.mark.parametrize(("kwargs", "expected"), [
    (dict(role="ward", code=None, remote=False, origin="http://127.0.0.1:5183", host="127.0.0.1:8000"), None),
    (dict(role="nurse", code=None, remote=False, origin="http://localhost:5173", host="127.0.0.1:8000"), None),
    (dict(role="nurse", code=None, remote=False, origin=None, host="127.0.0.1:8000"), None),
    (dict(role="nurse", code=None, remote=False, origin="https://evil.example", host="127.0.0.1:8000"), "bad_origin"),
    (dict(role="doctor", code=None, remote=False, origin=None, host="x"), "bad_role"),
    (dict(role="nurse", code=CODE, remote=True, origin="http://192.168.0.10:8000", host="192.168.0.10:8000"), None),
    (dict(role="ward", code=CODE, remote=True, origin="http://192.168.0.10:8000", host="192.168.0.10:8000"), "remote_role"),
    (dict(role="nurse", code="000000", remote=True, origin="http://192.168.0.10:8000", host="192.168.0.10:8000"), "bad_code"),
    (dict(role="nurse", code=None, remote=True, origin="http://192.168.0.10:8000", host="192.168.0.10:8000"), "bad_code"),
    (dict(role="nurse", code=CODE, remote=True, origin="http://evil.example", host="192.168.0.10:8000"), "bad_origin"),
    (dict(role="nurse", code=CODE, remote=True, origin=None, host="192.168.0.10:8000"), "bad_origin"),
])
def test_admit(kwargs: dict[str, Any], expected: str | None) -> None:
    assert R.admit(expected_code=CODE, lan=True, **kwargs) == expected


def test_admit_remote_refused_when_lan_is_off() -> None:
    assert R.admit("nurse", CODE, True, "http://192.168.0.10:8000", "192.168.0.10:8000", CODE, False) == "lan_off"
    assert R.admit("nurse", None, False, "http://127.0.0.1:5183", "127.0.0.1:8000", CODE, False) is None


def test_relay_forwards_between_local_screens_and_reports_presence() -> None:
    with make_client(local=True) as client:
        with client.websocket_connect(f"{R.WS_PATH}?role=ward", headers=LOCAL_ORIGIN) as ward:
            assert json.loads(ward.receive_text()) == {"relay": "presence", "version": 1, "ward": 1, "nurse": 0}
            with client.websocket_connect(f"{R.WS_PATH}?role=nurse", headers=LOCAL_ORIGIN) as nurse:
                assert json.loads(nurse.receive_text())["nurse"] == 1
                assert json.loads(ward.receive_text()) == {"relay": "presence", "version": 1, "ward": 1, "nurse": 1}
                card = msg("CARD_UPSERT", "ward", card={"id": "w-1"})
                ward.send_text(card)
                assert nurse.receive_text() == card, "내용을 바꾸지 않고 그대로 전달한다"
                reply = msg("CARD_REPLY", "nurse", cardIds=["w-1"], replyId="coming")
                nurse.send_text(reply)
                assert ward.receive_text() == reply
                # 전달하면 안 되는 메시지는 버리고 연결은 유지한다.
                nurse.send_text(msg("CARD_UPSERT", "nurse", card={}))
                nurse.send_text("not json")
                ack = msg("CARD_ACK", "nurse", cardIds=["w-1"])
                nurse.send_text(ack)
                assert ward.receive_text() == ack
            assert json.loads(ward.receive_text()) == {"relay": "presence", "version": 1, "ward": 1, "nurse": 0}


def test_relay_sends_nurse_messages_to_other_nurse_screens_too() -> None:
    with make_client(local=True) as client:
        with client.websocket_connect(f"{R.WS_PATH}?role=nurse", headers=LOCAL_ORIGIN) as a:
            a.receive_text()
            with client.websocket_connect(f"{R.WS_PATH}?role=nurse", headers=LOCAL_ORIGIN) as b:
                b.receive_text()
                a.receive_text()
                ack = msg("CARD_ACK", "nurse", cardIds=["w-1"])
                a.send_text(ack)
                assert b.receive_text() == ack, "다른 간호사 화면도 확인을 알아야 반복음을 멈춘다"


def test_local_connection_from_another_site_is_refused() -> None:
    with make_client(local=True) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"{R.WS_PATH}?role=nurse", headers={"origin": "https://evil.example"}):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"{R.WS_PATH}?role=doctor", headers=LOCAL_ORIGIN):
                pass


def test_remote_device_needs_code_and_can_only_be_a_nurse() -> None:
    with make_client(local=False) as client:
        for query in ("role=nurse", "role=nurse&code=000000", f"role=ward&code={CODE}"):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(f"{R.WS_PATH}?{query}", headers=SAME_ORIGIN):
                    pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"{R.WS_PATH}?role=nurse&code={CODE}", headers={"origin": "http://evil.example"}):
                pass
        with client.websocket_connect(f"{R.WS_PATH}?role=nurse&code={CODE}", headers=SAME_ORIGIN) as nurse:
            assert json.loads(nurse.receive_text()) == {"relay": "presence", "version": 1, "ward": 0, "nurse": 1}


def test_remote_device_cannot_press_the_patient_switch() -> None:
    with make_client(local=False) as client:
        with client.websocket_connect(f"{R.WS_PATH}?role=nurse&code={CODE}", headers=SAME_ORIGIN) as a:
            a.receive_text()
            with client.websocket_connect(f"{R.WS_PATH}?role=nurse&code={CODE}", headers=SAME_ORIGIN) as b:
                b.receive_text()
                a.receive_text()
                a.send_text(msg("SWITCH_PRESS", "nurse"))
                hello = msg("HELLO", "nurse")
                a.send_text(hello)
                assert b.receive_text() == hello, "스위치 입력은 버려지고 그다음 메시지만 온다"


def test_remote_device_is_refused_when_lan_is_off() -> None:
    with make_client(local=False, lan=False) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"{R.WS_PATH}?role=nurse&code={CODE}", headers=SAME_ORIGIN):
                pass
        assert client.get(R.INFO_PATH).json()["lan"] is False


def test_remote_guard_blocks_api_but_allows_pages_and_relay_info() -> None:
    remote = make_client(local=False)
    assert remote.get("/api/secret").status_code == 403
    assert remote.get("/health").status_code == 403
    assert remote.get("/docs").status_code == 403
    assert remote.post("/page").status_code == 403, "다른 기기는 읽기(GET)만"
    assert remote.get("/page").status_code == 200
    info = remote.get(R.INFO_PATH)
    assert info.status_code == 200
    body = info.json()
    assert body["relay"] is True and body["code_required"] is True and body["ws_path"] == R.WS_PATH and body["port"] == 8000
    assert "nurse_urls" not in body and CODE not in info.text, "접속 코드는 다른 기기에 알려 주지 않는다"

    local = make_client(local=True)
    assert local.get("/api/secret").status_code == 200
    assert local.get("/health").status_code == 200
    assert local.post("/page").status_code == 200
    body = local.get(R.INFO_PATH).json()
    assert body["code_required"] is False
    assert body["nurse_urls"] == [f"http://192.168.0.10:8000/?relay_code={CODE}#nurse"]
    assert make_client(local=True, lan=False).get(R.INFO_PATH).json()["nurse_urls"] == []


@pytest.mark.parametrize(("scope_type", "method", "path", "allowed"), [
    ("websocket", "GET", R.WS_PATH, True),
    ("websocket", "GET", "/ws/webcam", False),
    ("http", "GET", "/", True),
    ("http", "GET", "/assets/index-abc.js", True),
    ("http", "HEAD", "/index.html", True),
    ("http", "GET", R.INFO_PATH, True),
    ("http", "GET", R.OVERLAY_INFO_PATH, True),
    ("http", "GET", "/api/ward/profiles", False),
    ("http", "GET", "/api", False),
    ("http", "POST", "/api/record", False),
    ("http", "GET", "/health", False),
    ("http", "DELETE", "/", False),
])
def test_remote_allowed(scope_type: str, method: str, path: str, allowed: bool) -> None:
    assert R.RemoteGuard.remote_allowed(scope_type, method, path) is allowed
