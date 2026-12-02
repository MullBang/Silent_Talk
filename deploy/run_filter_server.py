"""시연 거르기 서버 실행기: server/server.py(원래 서버 + 거르기 점수 + 화면 중계)를 켠다.

run_server.py와 같은 이유로 이 파일을 거친다(콘솔 '빠른 편집' 끄기, 환경변수는 launch.py가 넘긴다).
  --mode filter : 이 PC 안에서만
  --mode tunnel : 터널 프로그램(cloudflared)으로 다른 네트워크의 기기에서도 간호사 화면을 연다
  --mode lan    : 같은 와이파이의 기기에서 간호사 화면을 연다 (Windows 방화벽이 한 번 묻는다)
작업 파일과 기록은 server/tmp, server/logs에 생긴다. 등록·내 목록은 원래 서버와 같은 backend/data를 쓴다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_common as bc  # noqa: E402

FILTER_MODES: tuple[str, ...] = ("filter", "tunnel", "lan")
MODE_FLAGS: dict[str, list[str]] = {"filter": [], "tunnel": ["--tunnel"], "lan": ["--lan"]}


def server_argv(mode: str, port: int) -> list[str]:
    """server/server.py에 넘길 명령줄 (sys.argv 모양).

    Raises:
        ValueError: 모르는 방식일 때
    """
    if mode not in MODE_FLAGS:
        raise ValueError(f"모르는 방식: {mode}")
    return [str(bc.FILTER_SERVER_SCRIPT), "--port", str(int(port)), *MODE_FLAGS[mode]]


def main(argv: list[str] | None = None) -> int:
    """거르기 서버를 켠다. 끝나면(창 닫기·Ctrl+C) 0, 켜지 못하면 1."""
    bc.setup_console()
    bc.disable_quick_edit()
    parser = argparse.ArgumentParser(description="Silent Talk 시연 거르기 서버")
    parser.add_argument("--mode", choices=FILTER_MODES, default="filter")
    parser.add_argument("--port", type=int, default=bc.BACKEND_PORT)
    args = parser.parse_args(argv)
    try:
        if not bc.FILTER_SERVER_SCRIPT.is_file():
            print(f"거르기 서버 파일이 없습니다: {bc.FILTER_SERVER_SCRIPT}", flush=True)
            return 1
        sys.path.insert(0, str(bc.FILTER_SERVER))
        import server as filter_server  # noqa: PLC0415  (server/server.py)

        print(f"Silent Talk {bc.SERVER_MODE_KO[args.mode]}: http://127.0.0.1:{args.port}  (이 창을 닫으면 서버가 꺼집니다)",
              flush=True)
        sys.argv = server_argv(args.mode, args.port)
        return int(filter_server.main() or 0)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001 - 창에 이유를 남긴다
        print(f"거르기 서버를 켜지 못했습니다: {type(exc).__name__}: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
