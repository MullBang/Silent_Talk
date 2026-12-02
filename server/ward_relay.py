"""병실 화면 중계: 환자 화면과 간호사 화면이 다른 기기에 있어도 메시지가 오가게 한다.

화면끼리 주고받던 메시지(frontend/src/ward/wardChannel.js)를 WebSocket으로 받아, 연결된 다른 화면들에 그대로 전달한다.
서버는 내용을 해석하거나 저장하지 않는다(간호사 화면이 켜지면 HELLO를 보내고, 환자 화면이 확인 전 카드를 다시 보낸다).

접근 제한
  - 이 PC의 화면: 환자·간호사 역할 모두, 접속 코드 없음.
  - 다른 기기: 간호사 역할만, 접속 코드가 맞아야 하고, 이 서버가 준 화면(같은 주소)에서 온 연결이어야 한다.
    다른 기기는 환자 화면의 스위치 입력(SWITCH_PRESS)을 보낼 수 없다.
  - RemoteGuard 미들웨어: 다른 기기는 화면 파일(GET)과 중계 통로·중계 안내만 쓸 수 있다. 인식·등록·목록 API는 이 PC만 쓴다.

'이 PC'의 판정 (local_request)
  접속 주소가 127.0.0.1이라는 것만으로는 이 PC로 보지 않는다. 터널 프로그램(cloudflared·ngrok 등)은 이 PC 안에서
  서버에 접속하므로, 인터넷에서 온 요청도 접속 주소는 127.0.0.1로 보인다. 그래서 아래를 모두 만족해야 이 PC다.
    - 접속 주소가 127.0.0.1(또는 ::1)
    - Host 머리글이 127.0.0.1·localhost (터널로 온 요청은 공개 주소가 들어 있다)
    - 대신 전달했다는 머리글(X-Forwarded-For, CF-Connecting-IP 등)이 하나도 없다
  하나라도 어긋나면 다른 기기로 본다(막는 쪽으로 틀린다).

이 파일은 원본 프로젝트 코드를 불러오지 않는다(시험에서 따로 돌릴 수 있다).
"""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import re
import secrets
import socket
import time
from typing import Any, Awaitable, Callable, Iterable, Mapping
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

WARD_APP_ID: str = "silent-talk-ward"
WARD_PROTOCOL_VERSION: int = 1
RELAY_VERSION: int = 1
WS_PATH: str = "/ws/ward-relay"
INFO_PATH: str = "/api/ward/relay-info"
OVERLAY_INFO_PATH: str = "/ward-overlay-info"
ROLES: tuple[str, ...] = ("ward", "nurse")
MAX_MESSAGE_BYTES: int = 64 * 1024
MAX_CONNECTIONS: int = 24
SEND_TIMEOUT_SEC: float = 5.0
"""한 화면으로 보내기가 이 시간 안에 끝나지 않으면 그 연결을 끊는다(느린 기기가 다른 화면을 막지 않게)."""

ALLOWED_TYPES: dict[str, frozenset[str]] = {
    "ward": frozenset({"CARD_UPSERT", "ROOM_STATE", "ROOM_CLOSED"}),
    "nurse": frozenset({"CARD_ACK", "CARD_REPLY", "HELLO", "SWITCH_PRESS"}),
}
LOCAL_ONLY_TYPES: frozenset[str] = frozenset({"SWITCH_PRESS"})
"""다른 기기가 보낼 수 없는 메시지 (환자 화면의 스위치를 원격으로 누르지 못하게)."""


def is_loopback(host: str | None) -> bool:
    """접속한 쪽 주소가 이 PC 자신인지 (127.0.0.0/8, ::1)."""
    try:
        return bool(host) and ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


FORWARD_HEADERS: tuple[str, ...] = (
    "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-forwarded-port", "x-real-ip", "forwarded", "via",
    "cf-connecting-ip", "cf-ray", "cf-visitor", "cdn-loop", "true-client-ip", "ngrok-trace-id",
)
"""대신 전달한 요청에 붙는 머리글 (터널·프록시). 하나라도 있으면 이 PC의 요청으로 보지 않는다."""
LOCAL_HOSTNAMES: frozenset[str] = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})

MAX_CODE_FAILURES: int = 20
"""이 시간(CODE_FAILURE_WINDOW_SEC) 안에 접속 코드가 이만큼 틀리면 잠깐 다른 기기의 접속을 모두 막는다."""
CODE_FAILURE_WINDOW_SEC: float = 60.0
CODE_LOCK_SEC: float = 60.0


def host_name(host_header: str | None) -> str | None:
    """Host 머리글에서 포트를 뗀 이름 (소문자). 없거나 형식이 틀리면 None."""
    try:
        if not host_header:
            return None
        value = str(host_header).strip().lower()
        if value.startswith("["):
            end = value.find("]")
            return value[: end + 1] if end > 0 else None
        return value.rsplit(":", 1)[0] if ":" in value else value
    except (AttributeError, ValueError):
        return None


def local_request(client_host: str | None, headers: Mapping[str, str]) -> bool:
    """이 요청이 이 PC의 화면·도구에서 직접 온 것인지 (터널·프록시로 전달된 요청은 아니다).

    Args:
        client_host: 접속한 쪽 주소.
        headers: 요청 머리글 (이름은 소문자).
    """
    try:
        if not is_loopback(client_host):
            return False
        if any(name in headers for name in FORWARD_HEADERS):
            return False
        return host_name(headers.get("host")) in LOCAL_HOSTNAMES
    except (AttributeError, TypeError):
        return False


def scope_headers(scope: Mapping[str, Any]) -> dict[str, str]:
    """ASGI scope의 머리글을 {소문자 이름: 값}으로."""
    out: dict[str, str] = {}
    try:
        for name, value in scope.get("headers") or []:
            out[name.decode("latin-1").lower()] = value.decode("latin-1")
    except (AttributeError, UnicodeError, ValueError):
        pass
    return out


def new_code(long: bool = False) -> str:
    """접속 코드. 같은 와이파이용은 숫자 6자리, 인터넷(터널)에 내놓을 때는 긴 코드(영문·숫자 24자)."""
    return secrets.token_hex(12) if long else f"{secrets.randbelow(1_000_000):06d}"


class FailureGate:
    """접속 코드를 계속 틀리는 시도를 늦춘다 (누가 보냈는지는 가리지 않는다: 터널 뒤에서는 주소를 믿을 수 없다)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._failures: list[float] = []
        self._locked_until = 0.0

    def locked(self) -> bool:
        """지금 다른 기기의 접속을 막는 중인지."""
        return self._clock() < self._locked_until

    def fail(self) -> None:
        """틀린 접속 코드 한 번."""
        now = self._clock()
        self._failures = [t for t in self._failures if now - t < CODE_FAILURE_WINDOW_SEC] + [now]
        if len(self._failures) >= MAX_CODE_FAILURES:
            self._locked_until = now + CODE_LOCK_SEC
            self._failures = []


def lan_addresses() -> list[str]:
    """이 PC의 사설망 IPv4 주소들 (휴대폰에서 열 주소를 안내하는 데 쓴다). 찾지 못하면 빈 목록."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))  # 실제로 보내지 않는다. 바깥으로 나가는 주소만 알아낸다.
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        for addr in socket.gethostbyname_ex(socket.gethostname())[2]:
            if addr not in found:
                found.append(addr)
    except OSError:
        pass
    out = []
    for addr in found:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if ip.version == 4 and ip.is_private and not ip.is_loopback and not ip.is_link_local:
            out.append(addr)
    return out


def check_message(text: str, role: str, remote: bool) -> str | None:
    """받은 메시지를 전달해도 되는지 본다.

    Args:
        text: 받은 글자 프레임.
        role: 보낸 연결의 역할 ('ward' 또는 'nurse').
        remote: 다른 기기에서 온 연결이면 True.

    Returns:
        전달하면 안 되는 사유(짧은 영문 코드). 전달해도 되면 None.
    """
    try:
        if len(text.encode("utf-8")) > MAX_MESSAGE_BYTES:
            return "too_large"
        data = json.loads(text)
    except (ValueError, UnicodeError):
        return "not_json"
    if not isinstance(data, dict):
        return "not_object"
    if data.get("app") != WARD_APP_ID or data.get("v") != WARD_PROTOCOL_VERSION:
        return "other_app"
    if data.get("from") != role:
        return "wrong_sender"
    kind = data.get("type")
    if kind not in ALLOWED_TYPES.get(role, frozenset()):
        return "type_not_allowed"
    if remote and kind in LOCAL_ONLY_TYPES:
        return "local_only"
    return None


def origin_host(origin: str | None) -> str | None:
    """Origin 머리글의 host[:port] (소문자). 없거나 형식이 틀리면 None."""
    try:
        if not origin:
            return None
        parts = urlsplit(origin)
        return parts.netloc.lower() if parts.scheme in ("http", "https") and parts.netloc else None
    except ValueError:
        return None


def admit(role: str | None, code: str | None, remote: bool, origin: str | None, host: str | None,
          expected_code: str, lan: bool, public_hosts: Iterable[str] = ()) -> str | None:
    """연결을 받아도 되는지 본다.

    Args:
        role: 요청한 역할.
        code: 요청에 실린 접속 코드.
        remote: 다른 기기에서 온 연결이면 True.
        origin: Origin 머리글 (브라우저가 붙인다).
        host: Host 머리글.
        expected_code: 서버의 접속 코드.
        lan: 다른 기기의 접속을 받는지 (같은 와이파이 또는 터널).
        public_hosts: 터널의 공개 주소 host들 (Origin이 이 가운데 하나여도 받는다).

    Returns:
        거절 사유(짧은 영문 코드). 받아도 되면 None.
    """
    if role not in ROLES:
        return "bad_role"
    ohost = origin_host(origin)
    if not remote:
        # 이 PC의 브라우저: 화면이 localhost·127.0.0.1 주소로 열린 것이어야 한다(다른 사이트가 몰래 붙지 못하게).
        # Origin이 없는 연결(브라우저가 아닌 도구)은 이 PC 안에서만 올 수 있으므로 받는다.
        if origin and (ohost is None or ohost.rsplit(":", 1)[0] not in ("localhost", "127.0.0.1", "[::1]")):
            return "bad_origin"
        return None
    if not lan:
        return "lan_off"
    if role != "nurse":
        return "remote_role"
    if not code or not hmac.compare_digest(str(code).encode(), expected_code.encode()):
        return "bad_code"
    allowed = {str(host).lower()} if host else set()
    allowed.update(h.lower() for h in public_hosts if h)
    if not ohost or ohost not in allowed:
        return "bad_origin"
    return None


class RelayHub:
    """연결된 화면 목록과 전달."""

    def __init__(self) -> None:
        # 목록을 바꾸는 곳에는 await가 없다(한 실행 흐름 안에서 끼어들 수 없다). 그래서 잠금 없이 쓴다.
        self._peers: dict[int, dict[str, Any]] = {}
        self._next_id = 0
        self._tasks: set[asyncio.Task[None]] = set()

    def counts(self) -> dict[str, int]:
        """역할별 연결 수."""
        out = {role: 0 for role in ROLES}
        for peer in self._peers.values():
            out[peer["role"]] += 1
        return out

    async def join(self, send: Callable[[str], Awaitable[None]], role: str, remote: bool) -> int | None:
        """연결을 등록한다. 자리가 없으면 None."""
        if len(self._peers) >= MAX_CONNECTIONS:
            return None
        self._next_id += 1
        peer_id = self._next_id
        self._peers[peer_id] = {"send": send, "role": role, "remote": remote}
        await self.announce()
        return peer_id

    def leave(self, peer_id: int) -> None:
        """연결을 지우고 남은 화면에 알린다.

        끊긴 연결의 처리기는 취소되는 중일 수 있으므로 여기서는 기다리지 않는다: 목록에서 바로 지우고,
        알림은 따로 도는 작업으로 보낸다(처리기가 취소돼도 남은 화면은 연결 수가 줄었다는 것을 안다).
        """
        if self._peers.pop(peer_id, None) is None:
            return
        try:
            task = asyncio.get_running_loop().create_task(self.announce())
        except RuntimeError:
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send_to(self, targets: Iterable[tuple[int, dict[str, Any]]], text: str) -> None:
        """여러 화면에 보낸다. 보내지 못한 연결은 지운다."""
        dead: list[int] = []

        async def one(peer_id: int, peer: dict[str, Any]) -> None:
            try:
                await asyncio.wait_for(peer["send"](text), SEND_TIMEOUT_SEC)
            except Exception:  # noqa: BLE001 - 끊긴 연결·시간 초과는 그 연결만 지운다
                dead.append(peer_id)

        await asyncio.gather(*(one(pid, peer) for pid, peer in targets))
        for pid in dead:
            self._peers.pop(pid, None)

    async def announce(self) -> None:
        """모든 화면에 지금 연결 수를 알린다 (화면이 '환자 화면 연결 없음' 등을 보이는 데 쓴다)."""
        text = json.dumps({"relay": "presence", "version": RELAY_VERSION, **self.counts()})
        await self._send_to(list(self._peers.items()), text)

    async def forward(self, sender_id: int, text: str) -> str | None:
        """보낸 화면을 뺀 모든 화면에 그대로 전달한다. 전달하지 않았으면 사유를 돌려준다."""
        sender = self._peers.get(sender_id)
        if sender is None:
            return "unknown_sender"
        reason = check_message(text, sender["role"], sender["remote"])
        if reason is not None:
            return reason
        await self._send_to([(pid, peer) for pid, peer in list(self._peers.items()) if pid != sender_id], text)
        return None


class RemoteGuard:
    """다른 기기에서 온 요청은 화면 파일(GET)과 중계에 필요한 주소만 허용하는 ASGI 미들웨어.

    인식·등록·목록 API, /health, 다른 WebSocket은 이 PC(127.0.0.1)에서 온 요청만 지나간다.
    """

    def __init__(self, app: Any, is_local: Callable[[str | None, Mapping[str, str]], bool] = local_request) -> None:
        self.app = app
        self.is_local = is_local

    @staticmethod
    def remote_allowed(scope_type: str, method: str, path: str) -> bool:
        """다른 기기에 허용하는 요청인지."""
        if scope_type == "websocket":
            return path == WS_PATH
        if method not in ("GET", "HEAD"):
            return False
        if path in (INFO_PATH, OVERLAY_INFO_PATH):
            return True
        blocked = ("/api", "/ws", "/health", "/docs", "/redoc", "/openapi.json")
        return not any(path == p or path.startswith(p + "/") for p in blocked)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        host = client[0] if client else None
        if (self.is_local(host, scope_headers(scope))
                or self.remote_allowed(scope["type"], scope.get("method", "GET"), scope.get("path", ""))):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": "이 주소는 서버가 켜진 PC에서만 쓸 수 있습니다."}, ensure_ascii=False).encode("utf-8")
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def install(app: FastAPI, *, port: int, lan: bool, code: str | None = None, tunnel: bool = False,
            is_local: Callable[[str | None, Mapping[str, str]], bool] = local_request,
            addresses: Callable[[], list[str]] = lan_addresses,
            clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """앱에 중계 통로(WebSocket), 중계 안내 주소, 접근 제한을 붙인다.

    Args:
        app: FastAPI 앱.
        port: 서버 포트 (화면이 중계 통로 주소를 만드는 데 쓴다).
        lan: 같은 와이파이의 다른 기기 접속을 받는지 (서버를 0.0.0.0으로 연다).
        code: 접속 코드 (없으면 새로 만든다. 터널이면 긴 코드).
        tunnel: 터널(인터넷)로 들어오는 다른 기기 접속을 받는지.
        is_local: 요청이 이 PC에서 직접 온 것인지 보는 함수 (시험용 주입 지점).
        addresses: 이 PC의 사설망 주소 목록 함수 (시험용 주입 지점).
        clock: 시각 함수 (시험용 주입 지점).

    Returns:
        {"hub", "code", "lan", "tunnel", "nurse_urls", "set_public_url", "public_urls"}
    """
    hub = RelayHub()
    relay_code = code or new_code(long=tunnel)
    gate = FailureGate(clock)
    remote_ok = lan or tunnel
    public_urls: list[str] = []

    def set_public_url(url: str) -> str | None:
        """터널의 공개 주소(https://이름)를 알려 준다. 받아들였으면 정리한 주소, 형식이 틀리면 None."""
        try:
            parts = urlsplit(str(url).strip())
            if parts.scheme not in ("http", "https") or not parts.netloc or parts.username or parts.password:
                return None
            base = f"{parts.scheme}://{parts.netloc.lower()}"
            if base not in public_urls:
                public_urls.append(base)
            return base
        except ValueError:
            return None

    def public_hosts() -> list[str]:
        return [urlsplit(u).netloc for u in public_urls]

    def nurse_urls() -> list[str]:
        out = [f"{base}/?relay_code={relay_code}#nurse" for base in public_urls] if tunnel else []
        if lan:
            out += [f"http://{addr}:{port}/?relay_code={relay_code}#nurse" for addr in addresses()]
        return out

    @app.get(INFO_PATH)
    def relay_info(request: Request) -> JSONResponse:
        """화면이 중계를 쓸 수 있는지, 어느 주소로 연결할지 알려 준다. 접속 코드와 휴대폰 주소는 이 PC에만 알려 준다."""
        client = request.client.host if request.client else None
        local = is_local(client, {k.lower(): v for k, v in request.headers.items()})
        # same_origin: 다른 기기는 화면을 받은 주소(같은 와이파이 주소 또는 터널 주소) 그대로 중계에 붙는다.
        # 이 PC의 화면(개발 서버 포함)은 port로 직접 붙는다.
        body: dict[str, Any] = {"relay": True, "version": RELAY_VERSION, "ws_path": WS_PATH, "port": port, "lan": lan,
                                "tunnel": tunnel, "code_required": not local, "same_origin": not local, **hub.counts()}
        if local:
            body["nurse_urls"] = nurse_urls()
            body["nurse_path"] = f"/?relay_code={relay_code}#nurse" if remote_ok else None
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.websocket(WS_PATH)
    async def relay_socket(ws: WebSocket) -> None:
        """중계 통로. 받은 메시지를 다른 화면들에 그대로 전달한다."""
        client = ws.client.host if ws.client else None
        remote = not is_local(client, {k.lower(): v for k, v in ws.headers.items()})
        role = ws.query_params.get("role")
        if remote and gate.locked():
            await ws.close(code=1008, reason="locked")
            return
        reason = admit(role, ws.query_params.get("code"), remote, ws.headers.get("origin"), ws.headers.get("host"),
                       relay_code, remote_ok, public_hosts())
        if reason is not None:
            if reason == "bad_code":
                gate.fail()
            await ws.close(code=1008, reason=reason)
            return
        await ws.accept()
        peer_id = await hub.join(ws.send_text, str(role), remote)
        if peer_id is None:
            await ws.close(code=1013, reason="full")
            return
        try:
            while True:
                text = await ws.receive_text()
                await hub.forward(peer_id, text)  # 전달하지 않은 메시지는 조용히 버린다(연결은 유지)
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001 - 형식이 틀린 프레임 등: 이 연결만 닫는다
            try:
                await ws.close(code=1003)
            except Exception:  # noqa: BLE001
                pass
        finally:
            hub.leave(peer_id)

    app.add_middleware(RemoteGuard, is_local=is_local)
    return {"hub": hub, "code": relay_code, "lan": lan, "tunnel": tunnel, "nurse_urls": nurse_urls,
            "set_public_url": set_public_url, "public_urls": public_urls, "gate": gate}


TUNNEL_URL_RE = re.compile(r"https://[a-z0-9-]+(?:\.[a-z0-9-]+)*\.trycloudflare\.com")


def find_tunnel_url(line: str) -> str | None:
    """cloudflared가 찍는 줄에서 임시 터널 주소(https://….trycloudflare.com)를 찾는다. 없으면 None."""
    try:
        match = TUNNEL_URL_RE.search(str(line).lower())
        return match.group(0) if match else None
    except (TypeError, ValueError):
        return None
