"""병실도우미 거르기 서버 — 원래 서버(backend/)에 '목록 밖 말 거르기 점수'(phrase.oov)와 화면 중계를 덧붙여 띄운다.

원래 서버 코드(backend/: 동결된 판정·기준값)는 고치지 않고 읽기만 한다. 아래에서 '원본'은 그 원래 서버 코드를 말한다.
서버 코드·모델·파이썬 작업 환경은 원본 것을 그대로 쓰고,
- 인식 워커만 이 폴더의 oov_worker.py(원본 워커 + phrase.oov)로 바꿔 끼우고,
- 응답 형식(PhraseMatch)에 선택 칸 oov를 더한다(없으면 키 자체가 없어 예전 응답과 같다).
- 병실 화면 중계(ward_relay.py)를 붙인다: 환자 화면과 간호사 화면이 다른 기기에 있어도 메시지가 오간다.
  --lan 을 주면 같은 와이파이의 다른 기기(휴대폰 등)가 간호사 화면을 열 수 있다(접속 코드 필요, 인식 API는 이 PC만).
  --tunnel 을 주면 터널 프로그램(cloudflared)으로 인터넷 주소를 하나 받아, 다른 네트워크의 기기도 간호사 화면을 열 수 있다.
  서버는 127.0.0.1에만 열어 두고 터널 프로그램이 대신 전달한다. 터널로 온 요청은 '다른 기기'로 판정한다(ward_relay.local_request).
이 서버가 만드는 작업 파일(tmp/, logs/)은 이 폴더(server/) 안에 생긴다. 등록·내 목록은 원래 서버와 같은 곳(backend/data)에
저장해 두 서버가 같은 등록과 목록을 쓴다(--data-dir로 바꿀 수 있다).
다른 기기에 주는 화면은 frontend/dist-relay 다(`npm run build:relay`: 화면을 받은 주소 그대로 서버를 부르는 빌드).

원본 서버와 같은 주소(기본 127.0.0.1:8000)를 쓴다. 원본 서버가 켜져 있으면 끄고 실행한다.

실행: `py -3.11 -B server.py` (또는 위 폴더의 실행_거르기서버.cmd), 같은 와이파이의 다른 기기까지: `--lan`,
다른 네트워크의 기기까지: `--tunnel` (cloudflared 필요. 다른 터널 프로그램을 직접 켰다면 `--tunnel --public-url https://…`)
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Optional

ROOT: Path = Path(__file__).resolve().parent
DEFAULT_ORIGIN: Path = ROOT.parent
"""립리딩 프로젝트 폴더 (이 파일의 위 폴더: backend/·frontend/가 있는 곳)."""
APP_ID: str = "ward-oov-overlay"
OOV_VERSION: str = "ward-oov-1"

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"  # 워커 프로세스에도 물려준다


def check_origin(origin: Path) -> None:
    """원본 폴더에 필요한 파일이 있는지 확인한다.

    Raises:
        RuntimeError: 필요한 파일이 없을 때.
    """
    needed = [origin / "backend" / "main.py", origin / "backend" / "services" / "olkavs_worker.py",
              origin / ".venv-olkavs" / "Scripts" / "python.exe", origin / ".venv-olkavs-roi" / "Scripts" / "python.exe",
              origin / "experiments" / "olkavs_official" / "weights" / "multiview_lip.pt"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise RuntimeError("원본 프로젝트에서 필요한 파일을 찾지 못했습니다:\n  " + "\n  ".join(missing))


def configure(origin: Path, data_dir: Path) -> None:
    """원본 서버 코드를 불러오기 전에 환경을 맞춘다 (작업 폴더·환경 변수·import 경로)."""
    try:
        for path in (ROOT / "tmp", ROOT / "logs", data_dir / "ward_profiles", data_dir / "ward_lists"):
            path.mkdir(parents=True, exist_ok=True)
        os.chdir(ROOT)  # 원본 서버는 tmp/·logs/를 '지금 작업 폴더' 아래에 만든다 → 이 폴더 안에 생긴다
        os.environ["LIPNET_MODEL_BACKEND"] = "olkavs"
        os.environ["LIPNET_WARD_PROFILE_DIR"] = str(data_dir / "ward_profiles")
        os.environ["LIPNET_WARD_LIST_DIR"] = str(data_dir / "ward_lists")
        os.environ["LIPNET_OLKAVS_ROI_PYTHON"] = str(origin / ".venv-olkavs-roi" / "Scripts" / "python.exe")
        os.environ["LIPNET_OLKAVS_INFER_PYTHON"] = str(origin / ".venv-olkavs" / "Scripts" / "python.exe")
        os.environ["WARD_OVERLAY_ORIGIN"] = str(origin)
        sys.path.insert(0, str(origin / "backend"))
    except OSError as exc:
        raise RuntimeError(f"실행 환경을 준비하지 못했습니다: {exc}") from exc


def allow_oov_field() -> None:
    """응답 형식 PhraseMatch에 선택 칸 oov를 더한다 (원본 schemas/models.py는 고치지 않고 메모리에서만).

    원본 형식은 모르는 칸을 버리므로, 라우터를 만들기 전에(= main을 불러오기 전에) 불러 둔다.

    Raises:
        RuntimeError: 형식을 바꾸지 못했을 때.
    """
    try:
        from pydantic.fields import FieldInfo
        from schemas import models  # 원본 backend/schemas/models.py

        absent = getattr(models, "_absent", None)
        kwargs: dict[str, Any] = {"default": None}
        if absent is not None:
            kwargs["exclude_if"] = absent  # 없으면 키 자체를 빼는 원본 규칙(rule·list와 같다)
        info = FieldInfo(annotation=Optional[dict[str, Any]], **kwargs)
        models.PhraseMatch.model_fields["oov"] = info
        models.PhraseMatch.__annotations__["oov"] = Optional[dict[str, Any]]
        for model in (models.PhraseMatch, models.ResultItem, models.ResultResponse):
            model.model_rebuild(force=True)
        probe = models.ResultItem(text="x", phrase={"id": "W01", "text": "t", "score": -1.0, "margin": 1.0,
                                                    "accepted": True, "oov": {"version": OOV_VERSION}})
        dumped = probe.model_dump()
        if (dumped.get("phrase") or {}).get("oov") != {"version": OOV_VERSION}:
            raise RuntimeError("oov 칸이 응답에 남지 않습니다")
        plain = models.ResultItem(text="x", phrase={"id": "W01", "text": "t", "score": -1.0, "margin": 1.0,
                                                    "accepted": True}).model_dump()
        if absent is not None and "oov" in (plain.get("phrase") or {}):
            raise RuntimeError("oov가 없을 때 키가 빠지지 않습니다")
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001 - pydantic 판이 달라 실패하면 한 문장으로 알린다
        raise RuntimeError(f"응답 형식에 oov 칸을 더하지 못했습니다: {type(exc).__name__}: {exc}") from exc


def make_app(origin: Path, data_dir: Path, port: int = 8000, lan: bool = False, tunnel: bool = False) -> Any:
    """원본 FastAPI 앱을 불러와 워커만 바꿔 끼우고 병실 화면 중계를 붙인 앱을 돌려준다.

    Args:
        origin: 원본 립리딩 프로젝트 폴더.
        data_dir: 등록·내 목록 저장 폴더.
        port: 서버 포트.
        lan: 다른 기기(같은 와이파이)의 간호사 화면 접속을 받는지.
        tunnel: 터널(인터넷)로 들어오는 간호사 화면 접속을 받는지.
    """
    check_origin(origin)
    configure(origin, data_dir)
    try:
        import config  # 원본 backend/config.py

        config.OLKAVS_WORKER_SCRIPT = str(ROOT / "oov_worker.py")
        # 이 서버가 주는 화면(http://127.0.0.1:포트)에서 온 등록·내 목록 요청도 받는다. 원본 서버의 Origin 검사는
        # 목록에 있는 주소만 통과시키므로, 이 서버 자신의 주소를 더한다(목록을 새로 만들지 않고 그 자리에 더해
        # 원본 코드가 이미 잡고 있는 목록에도 반영되게 한다). 터널·다른 기기의 주소는 더하지 않는다.
        for own in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            if own not in config.CORS_ORIGINS:
                config.CORS_ORIGINS.append(own)
        allow_oov_field()
        from fastapi.responses import JSONResponse
        from main import app  # 원본 backend/main.py
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"원본 서버 코드를 불러오지 못했습니다: {type(exc).__name__}: {exc}") from exc

    @app.get("/ward-overlay-info")
    def overlay_info() -> JSONResponse:
        """이 서버가 거르기 서버(거르기 점수·화면 중계 포함)인지 알려 준다."""
        return JSONResponse({"app": APP_ID, "oov": OOV_VERSION, "relay": True, "root": ROOT.parent.name})

    try:
        import ward_relay  # 이 폴더의 중계 모듈 (server.py와 같은 폴더)

        relay = ward_relay.install(app, port=port, lan=lan, tunnel=tunnel)
        app.state.ward_relay = relay
        dist = ROOT.parent / "frontend" / "dist-relay"
        if (dist / "index.html").is_file():
            from fastapi.staticfiles import StaticFiles

            class FreshStaticFiles(StaticFiles):
                """화면 파일을 '매번 새로 확인'하게 한다 (다시 빌드한 뒤 옛 화면이 보이지 않도록)."""

                async def get_response(self, path: str, scope: Any) -> Any:
                    response = await super().get_response(path, scope)
                    response.headers["Cache-Control"] = "no-cache"
                    return response

            # 다른 기기가 여는 간호사 화면. 맨 마지막에 붙여 API·중계 주소가 먼저 잡히게 한다.
            app.mount("/", FreshStaticFiles(directory=str(dist), html=True), name="ward-web")
        elif lan or tunnel:
            print("[주의] frontend/dist-relay 가 없어 다른 기기에 줄 화면이 없습니다. frontend에서 npm run build:relay 를 먼저 해 주세요.")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"병실 화면 중계를 붙이지 못했습니다: {type(exc).__name__}: {exc}") from exc
    return app


def find_cloudflared(explicit: str | None) -> str | None:
    """cloudflared 실행 파일 위치(전체 경로). 직접 준 경로 → 이 폴더(server/cloudflared.exe) → PATH 순서로 찾는다. 없으면 None."""
    try:
        if explicit:
            return str(Path(explicit).resolve()) if Path(explicit).is_file() else None
        local = ROOT / "cloudflared.exe"
        if local.is_file():
            return str(local)
        found = shutil.which("cloudflared")
        return str(Path(found).resolve()) if found else None
    except OSError:
        return None


RETRY_DELAYS_SEC: tuple[int, ...] = (5, 5)
"""터널 주소를 받지 못했을 때(요청 제한이 아닌 경우) 다시 켜 보기 전에 기다리는 시간들."""
RATE_LIMIT_DELAYS_SEC: tuple[int, ...] = (120, 300, 600, 900)
"""Cloudflare가 임시 터널 요청을 제한(429)했을 때 기다리는 시간들. 짧게 다시 요청하면 제한이 더 길어질 수 있어 길게 둔다."""


def is_rate_limited(lines: Any) -> bool:
    """cloudflared가 남긴 줄에 '요청이 너무 많음(429)'이 있는지."""
    try:
        return any("status 429" in str(line) or "429 too many" in str(line).lower() for line in lines)
    except TypeError:
        return False


def start_cloudflared(exe: str, port: int, on_url: Any, log_path: Path, sleep: Any = None) -> None:
    """cloudflared 임시 터널을 켜고, 공개 주소가 찍히면 on_url(주소)을 부른다. 서버가 끝날 때 함께 끈다.

    주소를 받지 못하고 끝나면 cloudflared가 남긴 마지막 줄을 보여 주고 다시 시도한다.
    - 보통의 실패: RETRY_DELAYS_SEC만큼 기다리며 몇 번.
    - 요청 제한(429): RATE_LIMIT_DELAYS_SEC만큼 길게 기다리며 몇 번 (서버는 그동안 그대로 돈다).
    cloudflared가 찍는 줄은 모두 log_path에 남긴다.

    Args:
        exe: cloudflared 실행 파일.
        port: 이 서버의 포트.
        on_url: 공개 주소(https://….trycloudflare.com)를 받는 함수.
        log_path: cloudflared 출력 기록 파일.
        sleep: 기다리는 함수(초) — 시험용 주입 지점. 기본은 서버가 꺼질 때 바로 멈추는 대기.
    """
    import collections
    import time

    import ward_relay

    state: dict[str, Any] = {"proc": None, "stopped": False}

    def wait(seconds: float) -> None:
        if sleep is not None:
            sleep(seconds)
            return
        end = time.monotonic() + seconds
        while not state["stopped"] and time.monotonic() < end:
            time.sleep(0.5)

    def run() -> None:
        plain_failures = 0
        limited_failures = 0
        attempt = 0
        while not state["stopped"]:
            attempt += 1
            try:
                proc = subprocess.Popen(  # noqa: S603 - server 폴더(또는 PATH)의 cloudflared만 실행한다
                    [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                    encoding="utf-8", errors="replace")
            except (OSError, ValueError) as exc:
                print(f"[주의] cloudflared를 켜지 못했습니다: {exc}", flush=True)
                return
            state["proc"] = proc
            tail: collections.deque[str] = collections.deque(maxlen=8)
            seen = False
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as log:
                    log.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} cloudflared 시작 ({attempt}번째) =====\n")
                    for line in proc.stdout or []:
                        log.write(line)
                        log.flush()
                        tail.append(line.rstrip())
                        if not seen:
                            url = ward_relay.find_tunnel_url(line)
                            if url:
                                seen = True
                                on_url(url)
            except (OSError, ValueError) as exc:
                tail.append(f"(출력을 읽지 못함: {type(exc).__name__}: {exc})")
            try:
                code = proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                code = None
            if state["stopped"]:
                return
            if seen:
                print(f"[주의] 터널이 끊겼습니다(cloudflared 종료 코드 {code}). 다른 네트워크의 기기는 연결되지 않습니다. "
                      "서버를 다시 켜면 새 주소를 받습니다.", flush=True)
                return
            limited = is_rate_limited(tail)
            if limited:
                delays, used = RATE_LIMIT_DELAYS_SEC, limited_failures
                limited_failures += 1
                print("[주의] Cloudflare가 임시 터널 요청을 잠시 막았습니다 (429: 짧은 시간에 터널을 여러 번 만들었을 때 나옵니다).")
            else:
                delays, used = RETRY_DELAYS_SEC, plain_failures
                plain_failures += 1
                print(f"[주의] 터널 주소를 받지 못했습니다 (종료 코드 {code}). cloudflared가 남긴 마지막 줄:")
                for item in tail or ["(아무것도 찍지 않고 끝남)"]:
                    print("    ", item[:220])
            if used >= len(delays):
                break
            delay = delays[used]
            if limited:
                print(f"    {delay // 60}분 뒤 자동으로 다시 시도합니다. 이 창은 그대로 두세요(껐다 켜면 요청이 또 쌓여 더 오래 막힐 수 있습니다).")
                print("    그동안 이 PC의 화면끼리는 그대로 됩니다.", flush=True)
            else:
                print(f"    {delay}초 뒤 다시 시도합니다…", flush=True)
            wait(delay)
        if state["stopped"]:
            return
        print(f"[주의] 터널을 켜지 못했습니다. 기록: {log_path}", flush=True)
        print("    이 PC의 화면끼리는 그대로 됩니다. 한참 뒤(30분 이상) 서버를 다시 켜거나, 같은 와이파이·핫스팟 방식"
              "(이름에 '다른기기'가 붙은 실행 파일)을 써 주세요.", flush=True)

    threading.Thread(target=run, daemon=True).start()

    def stop() -> None:
        state["stopped"] = True
        try:
            proc = state["proc"]
            if proc is not None and proc.poll() is None:
                proc.terminate()
        except OSError:
            pass

    atexit.register(stop)


def running_kind(url: str) -> str | None:
    """그 주소에 떠 있는 서버 종류: 'overlay'(이 서버) / 'other'(원본 서버 등) / None(없음)."""
    try:
        with urllib.request.urlopen(url + "/ward-overlay-info", timeout=1) as response:
            if json.load(response).get("app") == APP_ID:
                return "overlay"
    except (OSError, ValueError):
        pass
    try:
        with urllib.request.urlopen(url + "/health", timeout=1):
            return "other"
    except OSError:
        return None


def main() -> int:
    """명령줄 진입점."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # 도움말(--help)도 한글 콘솔(cp949)에서 깨지지 않게 먼저 맞춘다
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000, help="포트 (기본 8000: 화면이 요청을 보내는 주소)")
    parser.add_argument("--origin", type=Path, default=DEFAULT_ORIGIN, help="립리딩 프로젝트 폴더 (기본: 이 폴더의 위 폴더)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="등록·내 목록 저장 폴더 (기본: <프로젝트>/backend/data — 원래 서버와 같은 곳)")
    parser.add_argument("--lan", action="store_true",
                        help="같은 와이파이의 다른 기기가 간호사 화면을 열 수 있게 한다 (접속 코드 필요, 인식 API는 이 PC만)")
    parser.add_argument("--tunnel", action="store_true",
                        help="터널(인터넷 주소)로 다른 네트워크의 기기가 간호사 화면을 열 수 있게 한다 (cloudflared 필요)")
    parser.add_argument("--public-url", default=None,
                        help="--tunnel과 함께: 터널 프로그램을 직접 켰을 때 그 공개 주소 (https://…). 주면 cloudflared를 켜지 않는다")
    parser.add_argument("--cloudflared", default=None, help="cloudflared 실행 파일 경로 (기본: PATH 또는 server/cloudflared.exe)")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    try:
        kind = running_kind(url)
        if kind == "overlay":
            print("이미 켜져 있습니다:", url)
            return 0
        if kind == "other":
            print(f"[실패] {url} 주소를 다른 서버(원본 서버일 수 있음)가 쓰고 있습니다. 그 서버를 끄고 다시 실행해 주세요.")
            return 1
        print("병실도우미 거르기 서버(거르기 점수·화면 중계 포함)를 준비합니다…")
        sys.path.insert(0, str(ROOT))
        origin = args.origin.resolve()
        data_dir = args.data_dir.resolve() if args.data_dir else origin / "backend" / "data"
        app = make_app(origin, data_dir, port=args.port, lan=args.lan, tunnel=args.tunnel)
    except RuntimeError as exc:
        print("[실패]", exc)
        return 1
    print(f"서버 주소 {url} · 인식 모델을 불러오는 동안(10~60초) 첫 인식이 느릴 수 있습니다. 이 창을 닫으면 꺼집니다.")
    print("이 PC의 화면 주소: http://localhost:5173 (개발 PC는 병실도우미_실행.bat, 시연 노트북은 실행 파일이 함께 엽니다)")
    relay = app.state.ward_relay
    if args.lan:
        urls = [u for u in relay["nurse_urls"]() if u.startswith("http://")]
        print("다른 기기(같은 와이파이)에서 간호사 화면 열기:")
        for item in urls:
            print("   ", item)
        if not urls:
            print("    이 PC의 와이파이 주소를 찾지 못했습니다. 와이파이 연결을 확인해 주세요.")
        print("    Windows 방화벽이 물으면 '개인 네트워크'만 허용해 주세요. 주소의 relay_code는 서버를 켤 때마다 바뀝니다.")
    if args.tunnel:
        suffix = f"/?relay_code={relay['code']}#nurse"

        def announce(url: str) -> None:
            base = relay["set_public_url"](url)
            if base:
                print()
                print("다른 네트워크의 기기에서 간호사 화면 열기 (이 주소를 간호사 역 휴대폰으로 보내세요):")
                print("   ", base + suffix)
                print("    이 주소를 아는 사람은 누구나 간호사 화면을 열 수 있습니다. 시연이 끝나면 이 창을 닫아 주세요.")
                print(flush=True)
            else:
                print(f"[주의] 공개 주소 형식이 올바르지 않습니다: {url}")

        print("터널 모드: 인터넷에서 온 요청은 간호사 화면과 중계만 쓸 수 있습니다(인식·등록·목록은 이 PC만).")
        if args.public_url:
            announce(args.public_url)
        else:
            exe = find_cloudflared(args.cloudflared)
            if exe:
                print("cloudflared 임시 터널을 켭니다. 주소가 나올 때까지 몇 초 걸립니다…")
                start_cloudflared(exe, args.port, announce, ROOT / "logs" / "cloudflared.log")
            else:
                print("[주의] cloudflared를 찾지 못했습니다. 아래 둘 중 하나로 해 주세요.")
                print("    1) cloudflared를 설치하거나 cloudflared.exe를 server 폴더에 두고 다시 실행")
                print(f"    2) 다른 터널 프로그램을 직접 켜고(대상 http://127.0.0.1:{args.port}), 받은 주소 뒤에 아래를 붙여 열기")
                print("      ", suffix)
    import uvicorn

    uvicorn.run(app, host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
