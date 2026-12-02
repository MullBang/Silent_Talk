"""깃허브에서 받은 폴더에 빠진 것을 받아 채운다 (install.py 2단계가 부른다).

저장소에는 큰 파일과 다른 곳의 코드가 들어 있지 않다. 시연 노트북 묶음(build_bundle.py)에는 모두 들어 있으므로
묶음에서는 아무것도 받지 않는다. 깃허브에서 받은 폴더(Download ZIP·git clone)에서는 아래를 채운다.

  1. 공식 모델 코드  experiments/olkavs_official/upstream
       ← github.com/IIP-Sogang/olkavs-avspeech 의 고정 commit zip. 파일마다 git 지문(deploy/upstream_tree.json)을 확인한다.
  2. 모델 가중치     experiments/olkavs_official/weights/multiview_lip.pt (약 304MB)
       ← 공식 저장소 README가 알려 주는 Google Drive 파일. SHA-256(scripts/olkavs_transcribe.py)을 확인한다.
  3. 화면           frontend/dist, frontend/dist-relay
       ← deploy/prebuilt(저장소에 넣어 둔 빌드 결과) + frontend/public + MediaPipe wasm(npm 등록소 꾸러미, sha512 확인)
  4. 병실 기준값     deploy/ward_thresholds.json ← deploy/prebuilt/ward_thresholds.json (동결 파일에서 만든 값)
  5. 터널 프로그램   server/cloudflared.exe ← github.com/cloudflare/cloudflared 배포판 (못 받아도 터널 방식만 못 쓴다)

받은 파일은 지문이 맞을 때만 제자리에 둔다. 받다가 끊기면 다시 실행할 때 이어서 받는다(deploy/runtime/downloads).
파이썬으로 받지 못하면(새 Windows에 인증서가 아직 없을 때, 보안 프로그램이 파이썬 연결을 막을 때 등) Windows에
들어 있는 curl.exe로 다시 받는다.
표준 라이브러리만 쓴다(설치 전 시스템 파이썬으로 돈다).
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_common as bc  # noqa: E402

USER_AGENT = "SilentTalk-setup/1.0 (Python-urllib)"
"""받을 때 보내는 프로그램 이름. 사용자·기기 정보는 넣지 않는다."""

UPSTREAM_REPO = "IIP-Sogang/olkavs-avspeech"
UPSTREAM_ZIP_URL = "https://github.com/" + UPSTREAM_REPO + "/archive/{commit}.zip"
UPSTREAM_TREE_SCHEMA = "silenttalk-upstream-tree-v1"

WEIGHTS_FILE_ID = "1nFLZHVwKgYrds-JJbFDJPlu5DJ1jeubC"
"""공식 저장소 README의 공유 폴더에 있는 multiview_lip.pt (experiments/olkavs_official/verify_model.py와 같은 파일)."""
WEIGHTS_URL = "https://drive.usercontent.google.com/download?id=" + WEIGHTS_FILE_ID + "&export=download&confirm=t"
WEIGHTS_PAGE = "https://drive.google.com/file/d/" + WEIGHTS_FILE_ID + "/view"
WEIGHTS_BYTES = 304_202_492

CLOUDFLARED_VERSION = "2026.11.2"
CLOUDFLARED_URL = ("https://github.com/cloudflare/cloudflared/releases/download/" + CLOUDFLARED_VERSION
                   + "/cloudflared-windows-amd64.exe")
CLOUDFLARED_SHA256 = "555b46c85582461d189cac30d14ad05480d612613801be9f110b8ce08c5b2113"
CLOUDFLARED_BYTES = 55_470_800

VC_REDIST_SIGNER = "O=Microsoft Corporation"

PREBUILT_SCHEMA = "silenttalk-prebuilt-v1"
SCREEN_BUILDS: dict[str, str] = {"screen": "dist", "screen-relay": "dist-relay"}
"""deploy/prebuilt 안 폴더 이름 → frontend 안 빌드 폴더 이름."""
SCREEN_SOURCE_DIRS: tuple[str, ...] = ("frontend/src", "frontend/public")
SCREEN_SOURCE_FILES: tuple[str, ...] = (
    "frontend/index.html", "frontend/package.json", "frontend/package-lock.json", "frontend/vite.config.js",
    "frontend/tailwind.config.js", "frontend/postcss.config.js", "frontend/.env.relay")
"""화면 빌드 결과를 정하는 원본. 이 지문이 deploy/prebuilt/manifest.json과 다르면 준비물이 낡은 것이다."""
_WASM_NAME = re.compile(r"^[\w.-]+\.(wasm|js)$")
_CHUNK = 1024 * 1024


def downloads_dir() -> Path:
    """받는 중인 파일을 두는 폴더 (deploy/runtime/downloads, 저장소에는 넣지 않는다)."""
    return bc.RUNTIME / "downloads"


def prebuilt_dir() -> Path:
    """저장소에 넣어 둔 준비물 폴더 (deploy/prebuilt)."""
    return bc.DEPLOY / "prebuilt"


def upstream_tree_path() -> Path:
    """공식 모델 코드 파일 목록(지문) 파일."""
    return bc.DEPLOY / "upstream_tree.json"


def screens_state_path() -> Path:
    """준비물로 채운 화면 기록 (어느 준비물로 만들었는지)."""
    return bc.RUNTIME / "prebuilt_screens.json"


class HtmlReply(Exception):
    """파일 대신 웹 페이지가 왔다 (Google Drive의 확인·한도 초과 화면 등). body는 앞부분 글자다."""

    def __init__(self, body: str):
        super().__init__("html reply")
        self.body = body


# ---------------------------------------------------------------------------
# 지문
# ---------------------------------------------------------------------------

def git_blob_sha1(data: bytes) -> str:
    """git이 파일 내용에 붙이는 지문(blob SHA-1). 공식 코드 zip의 파일이 고정 commit의 내용과 같은지 볼 때 쓴다."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()  # noqa: S324 - git 형식 그대로


def integrity_matches(path: Path, integrity: str) -> bool:
    """npm 형식 지문("sha512-<base64>")이 파일과 맞는지."""
    try:
        algorithm, _, encoded = integrity.partition("-")
        if algorithm not in ("sha512", "sha256", "sha384") or not encoded:
            return False
        digest = hashlib.new(algorithm)
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(block)
        return base64.b64encode(digest.digest()).decode("ascii") == encoded
    except (OSError, ValueError):
        return False


def _file_sha256(path: Path) -> str | None:
    """파일 SHA-256. 읽지 못하면 None."""
    try:
        return bc.sha256_file(path)
    except bc.BundleError:
        return None


def screen_source_sha256(root: Path | None = None) -> str:
    """화면 원본(frontend/src·public·설정 파일)의 지문.

    줄바꿈은 LF로 맞춰 센다(Windows에서 받은 저장소는 CRLF일 수 있다). 0 바이트가 들어 있는 파일은 그대로 센다.

    Raises:
        BundleError: 원본 파일을 읽지 못했을 때.
    """
    base = root or bc.ROOT
    paths: list[Path] = []
    for rel in SCREEN_SOURCE_DIRS:
        folder = base / rel
        if folder.is_dir():
            paths.extend(p for p in folder.rglob("*") if p.is_file())
    paths.extend(base / rel for rel in SCREEN_SOURCE_FILES if (base / rel).is_file())
    digest = hashlib.sha256()
    try:
        for path in sorted(paths, key=lambda p: p.relative_to(base).as_posix()):
            data = path.read_bytes()
            if b"\x00" not in data:
                data = data.replace(b"\r\n", b"\n")
            digest.update(path.relative_to(base).as_posix().encode("utf-8") + b"\x00")
            digest.update(hashlib.sha256(data).digest())
    except OSError as exc:
        raise bc.BundleError(f"화면 원본 파일을 읽지 못했습니다: {exc}") from exc
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 받기
# ---------------------------------------------------------------------------

def _open(url: str, offset: int, timeout: float) -> Any:
    """주소를 연다. offset이 있으면 그 바이트부터 달라고 한다."""
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)  # noqa: S310


class DiskFull(bc.BundleError):
    """받다가 디스크가 가득 찼다 (다른 방법으로 다시 받아도 소용없다)."""


def is_certificate_problem(exc: BaseException) -> bool:
    """HTTPS 인증서를 확인하지 못한 오류인지. 새로 설치한 Windows에서는 필요한 루트 인증서가 아직 없을 수 있다
    (브라우저나 Windows 프로그램이 처음 접속할 때 내려받는다. 파이썬은 내려받지 않는다)."""
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in f"{exc} {reason}"


def curl_path() -> str | None:
    """Windows에 들어 있는 curl.exe (Windows 10 1803부터). 없으면 PATH에서 찾고, 그래도 없으면 None."""
    try:
        builtin = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "curl.exe"
        if builtin.is_file():
            return str(builtin)
    except OSError:
        pass
    return shutil.which("curl.exe") or shutil.which("curl")


def _run_curl(curl: str, args: list[str], url: str, limit: float) -> subprocess.CompletedProcess:
    """curl을 한 번 돌린다. 오래된 curl이 모르는 옵션은 빼고 다시 돌린다."""
    base = [curl, "--location", "--fail", "--silent", "--show-error", "--retry", "3", "--retry-delay", "3",
            "--connect-timeout", "30", "--user-agent", USER_AGENT, "--write-out", "%{content_type}"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    done = subprocess.run([*base, "--ssl-revoke-best-effort", *args, url], capture_output=True, text=True,
                          errors="replace", timeout=limit, creationflags=flags)
    if done.returncode == 2:  # 옵션을 모르는 옛 curl
        done = subprocess.run([*base, *args, url], capture_output=True, text=True, errors="replace", timeout=limit,
                              creationflags=flags)
    return done


def curl_download(url: str, part: Path, label: str, log: Any, expected_bytes: int | None = None,
                  reject_html: bool = False, limit: float = 3600.0) -> Path:
    """Windows에 들어 있는 curl.exe로 받는다 (Windows 인증서 저장소와 Windows 프록시 설정을 쓴다).

    Raises:
        BundleError: curl이 없거나 받지 못했을 때.
        HtmlReply: reject_html이고 웹 페이지가 왔을 때.
    """
    curl = curl_path()
    if not curl:
        raise bc.BundleError("curl.exe를 찾지 못했습니다.")
    try:
        resume = expected_bytes is not None and part.is_file() and 0 < part.stat().st_size < expected_bytes
        if not resume:
            _remove(part)
        done = _run_curl(curl, ["--output", str(part), *(["--continue-at", "-"] if resume else [])], url, limit)
        if done.returncode != 0 and resume:  # 이어 받기가 안 되면 처음부터
            _remove(part)
            done = _run_curl(curl, ["--output", str(part)], url, limit)
    except (OSError, subprocess.SubprocessError) as exc:
        raise bc.BundleError(f"curl 실행 실패: {type(exc).__name__}: {exc}"[:200]) from exc
    if done.returncode != 0 or not part.is_file():
        text = (done.stderr or "").strip().splitlines()
        raise bc.BundleError(f"curl 종료 코드 {done.returncode}: {text[-1] if text else ''}"[:240])
    if reject_html and (done.stdout or "").strip().lower().startswith("text/html"):
        try:
            body = part.read_bytes()[:400_000].decode("utf-8", errors="replace")
        except OSError:
            body = ""
        _remove(part)
        raise HtmlReply(body)
    if expected_bytes is not None and part.stat().st_size != expected_bytes:
        size = part.stat().st_size
        if size > expected_bytes:
            _remove(part)
        raise bc.BundleError(f"크기가 다릅니다({size} / {expected_bytes}바이트)")
    return part


def download(url: str, part: Path, label: str, log: Any, expected_bytes: int | None = None, reject_html: bool = False,
             attempts: int = 5, timeout: float = 60.0) -> Path:
    """파일을 part 경로에 받는다. 파이썬으로 받지 못하면 Windows에 들어 있는 curl.exe로 한 번 더 받는다.

    인자와 돌려주는 값은 download_with_python과 같다.

    Raises:
        BundleError: 두 방법 모두 받지 못했을 때. 까닭을 둘 다 적는다.
        HtmlReply: reject_html이고 웹 페이지가 왔을 때.
    """
    try:
        return download_with_python(url, part, label, log, expected_bytes, reject_html, attempts, timeout)
    except DiskFull:
        raise
    except bc.BundleError as first:
        if not curl_path():
            raise
        log.info(f"{label}: 파이썬으로 받지 못했습니다. Windows에 들어 있는 curl로 다시 받습니다 "
                 "(진행 표시 없이 몇 분 걸릴 수 있습니다)...")
        try:
            return curl_download(url, part, label, log, expected_bytes, reject_html)
        except bc.BundleError as second:
            raise bc.BundleError(f"{first.message} / curl로도 받지 못했습니다: {second.message}", first.hint) from second


def download_with_python(url: str, part: Path, label: str, log: Any, expected_bytes: int | None = None,
                         reject_html: bool = False, attempts: int = 5, timeout: float = 60.0) -> Path:
    """파일을 part 경로에 받는다. 받다 만 파일이 있으면 이어서 받고, 끊기면 몇 번 다시 시도한다.

    Args:
        url: 받을 주소.
        part: 받는 중인 파일 경로(지문 확인 뒤 부르는 쪽이 제자리로 옮긴다).
        label: 화면에 보일 이름.
        log: install.Log 같은 기록기(info·warn).
        expected_bytes: 알고 있는 크기(있으면 다 받았는지 확인한다).
        reject_html: 웹 페이지가 오면 HtmlReply를 낸다.
        attempts: 시도 횟수.
        timeout: 응답을 기다리는 시간(초).

    Returns:
        part 경로.

    Raises:
        BundleError: 받지 못했을 때.
        HtmlReply: reject_html이고 웹 페이지가 왔을 때.
    """
    try:
        part.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise bc.BundleError(f"받는 폴더를 만들지 못했습니다: {part.parent} ({exc})") from exc
    last = ""
    for attempt in range(1, attempts + 1):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            if expected_bytes is not None and offset == expected_bytes:
                return part
            if expected_bytes is not None and offset > expected_bytes:
                part.unlink()
                offset = 0
            try:
                response = _open(url, offset, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and offset > 0:  # 이미 끝까지 받은 파일
                    if expected_bytes is None:
                        return part
                    part.unlink()
                    continue
                raise
            with response:
                kind = (response.headers.get("Content-Type") or "").lower()
                if reject_html and kind.startswith("text/html"):
                    raise HtmlReply(response.read(400_000).decode("utf-8", errors="replace"))
                resumed = offset > 0 and response.status == 206
                if offset > 0 and not resumed:
                    offset = 0  # 서버가 이어 받기를 받아 주지 않으면 처음부터
                length = response.headers.get("Content-Length")
                total = (offset + int(length)) if length and length.isdigit() else expected_bytes
                done, shown = offset, time.monotonic()
                with open(part, "ab" if resumed else "wb") as handle:
                    while True:
                        block = response.read(_CHUNK)
                        if not block:
                            break
                        handle.write(block)
                        done += len(block)
                        if time.monotonic() - shown >= 8.0:
                            shown = time.monotonic()
                            if total:
                                log.info(f"{label}: {done / 1e6:.0f} / {total / 1e6:.0f}MB ({done * 100 // total}%)")
                            else:
                                log.info(f"{label}: {done / 1e6:.0f}MB 받음")
            if expected_bytes is not None and part.stat().st_size != expected_bytes:
                last = f"크기가 다릅니다({part.stat().st_size} / {expected_bytes}바이트)"
                if part.stat().st_size > expected_bytes:
                    part.unlink()
                continue
            return part
        except HtmlReply:
            raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"[:200]
            if bc.text_mentions_disk_full(last):
                raise DiskFull(f"{label}을(를) 받다가 디스크가 가득 찼습니다.", "공간을 비운 뒤 다시 실행하세요.") from exc
            if is_certificate_problem(exc):
                last = "HTTPS 인증서를 확인하지 못했습니다(" + last + ")"
                break  # 다시 해도 같다. 부르는 쪽이 curl로 받는다
            if attempt < attempts:
                log.info(f"{label}: 받다가 끊겼습니다({last}). 잠시 뒤 이어서 받습니다 ({attempt}/{attempts}).")
                time.sleep(min(3.0 * attempt, 12.0))
    raise bc.BundleError(f"{label}을(를) 받지 못했습니다: {last}",
                         "인터넷 연결(와이파이·보안 프로그램·프록시)을 확인하고 설치.bat을 다시 실행하세요. 받은 데까지는 이어서 "
                         "받습니다. 학교·회사 망에서 막히면 휴대폰 테더링으로 해 보세요.")


def reachable(url: str, timeout: float = 15.0) -> tuple[bool, str]:
    """주소에 닿는지 (응답이 오면 닿는 것이다). 파이썬으로 안 되면 curl로 한 번 더 본다.

    Returns:
        (닿는지, 안 닿을 때의 까닭)
    """
    reason = ""
    try:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout):  # noqa: S310 - 부르는 쪽이 정한 고정 주소
            return True, ""
    except urllib.error.HTTPError:
        return True, ""
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        reason = str(getattr(exc, "reason", exc))[:200]
    curl = curl_path()
    if curl:
        try:
            done = subprocess.run([curl, "--head", "--silent", "--location", "--connect-timeout", str(int(timeout)),
                                   "--max-time", str(int(timeout * 2)), "--output", os.devnull,
                                   "--write-out", "%{http_code}", "--user-agent", USER_AGENT, url],
                                  capture_output=True, text=True, errors="replace", timeout=timeout * 3,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if done.returncode == 0 and (done.stdout or "").strip().isdigit() and (done.stdout or "").strip() != "000":
                return True, ""
        except (OSError, subprocess.SubprocessError):
            pass
    return False, reason


def _remove(path: Path) -> None:
    """파일이나 폴더를 지운다(없어도 된다)."""
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 1. 공식 모델 코드
# ---------------------------------------------------------------------------

def load_upstream_tree(expected_commit: str) -> dict[str, str]:
    """deploy/upstream_tree.json을 읽어 {파일 경로: git 지문}을 돌려준다.

    Raises:
        BundleError: 파일이 없거나 commit이 인식 코드의 값과 다를 때.
    """
    data = bc.load_json(upstream_tree_path(), None)
    if not isinstance(data, dict) or data.get("schema") != UPSTREAM_TREE_SCHEMA or not isinstance(data.get("files"), dict):
        raise bc.BundleError("공식 모델 코드 파일 목록(deploy/upstream_tree.json)이 없거나 깨졌습니다.",
                             "저장소를 처음부터 다시 받아 주세요.")
    if data.get("commit") != expected_commit:
        raise bc.BundleError("공식 모델 코드 파일 목록의 commit이 인식 코드와 다릅니다.",
                             "개발 PC에서 deploy/build_prebuilt.py를 다시 실행해 커밋해야 합니다.")
    files: dict[str, str] = {}
    for name, sha in data["files"].items():
        pure = PurePosixPath(str(name))
        if pure.is_absolute() or ".." in pure.parts or not re.fullmatch(r"[0-9a-f]{40}", str(sha)) or "\\" in str(name):
            raise bc.BundleError(f"공식 모델 코드 파일 목록에 잘못된 줄이 있습니다: {name}")
        files[pure.as_posix()] = str(sha)
    return files


def load_commit_object(expected_commit: str) -> bytes | None:
    """deploy/upstream_tree.json에 적어 둔 고정 commit의 원문(git commit 객체). 지문이 commit 값과 맞을 때만 돌려준다."""
    try:
        data = bc.load_json(upstream_tree_path(), None)
        raw = base64.b64decode(data["commit_object"], validate=True)
        if hashlib.sha1(b"commit %d\x00" % len(raw) + raw).hexdigest() == expected_commit:  # noqa: S324 - git 형식
            return raw
    except (KeyError, TypeError, ValueError):
        pass
    return None


def write_minimal_git(repo: Path, commit: str, commit_object: bytes | None = None) -> None:
    """commit 확인에 필요한 만큼의 .git 폴더를 만든다 (HEAD에 commit 값을 적는다. 이력과 파일 객체는 없다).

    commit_object(고정 commit의 원문)를 주면 객체 하나를 함께 넣어, 진짜 git의 `rev-parse HEAD`도 같은 값을 낸다.
    """
    git_dir = repo / ".git"
    (git_dir / "objects").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads").mkdir(parents=True, exist_ok=True)
    (git_dir / "HEAD").write_text(commit + "\n", encoding="utf-8")
    if commit_object is not None:
        loose = git_dir / "objects" / commit[:2] / commit[2:]
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_bytes(zlib.compress(b"commit %d\x00" % len(commit_object) + commit_object))
    (git_dir / "description").write_text(
        f"Silent Talk installer: files of {UPSTREAM_REPO} at {commit} (no history)\n", encoding="utf-8")


def unpack_upstream(archive: Path, files: dict[str, str], commit: str, staging: Path) -> None:
    """공식 코드 zip을 staging 폴더에 푼다. 파일 목록과 지문이 모두 맞아야 한다.

    Raises:
        BundleError: zip이 깨졌거나 내용이 고정 commit과 다를 때.
    """
    _remove(staging)
    try:
        with zipfile.ZipFile(archive) as bundle:
            members: dict[str, zipfile.ZipInfo] = {}
            for info in bundle.infolist():
                if info.is_dir():
                    continue
                _, _, inner = info.filename.partition("/")  # 맨 위 폴더(olkavs-avspeech-<commit>/)를 뗀다
                members[inner] = info
            if set(members) != set(files):
                extra, missing = sorted(set(members) - set(files))[:3], sorted(set(files) - set(members))[:3]
                raise bc.BundleError("받은 공식 모델 코드의 파일 목록이 고정 commit과 다릅니다.",
                                     f"더 있음 {extra}, 없음 {missing}. 잠시 뒤 다시 실행해 보세요.")
            for name, sha in files.items():
                data = bundle.read(members[name])
                if git_blob_sha1(data) != sha:
                    raise bc.BundleError(f"받은 공식 모델 코드의 파일 내용이 고정 commit과 다릅니다: {name}",
                                         "잠시 뒤 다시 실행해 보세요.")
                target = staging.joinpath(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        write_minimal_git(staging, commit, load_commit_object(commit))
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        _remove(staging)
        raise bc.BundleError(f"공식 모델 코드 zip을 풀지 못했습니다: {exc}", "설치.bat을 다시 실행하면 새로 받습니다.") from exc
    except bc.BundleError:
        _remove(staging)
        raise


def ensure_upstream(log: Any) -> str:
    """공식 모델 코드가 없으면 받아 둔다. 돌려주는 값: "present"(이미 있음) 또는 "fetched"."""
    expected = bc.core_constants()["upstream_commit"]
    try:
        have: str | None = bc.read_head_commit(bc.UPSTREAM)
    except ValueError:
        have = None
    if have == expected and (bc.UPSTREAM / "configs" / "v_inference.yaml").is_file():
        return "present"
    try:
        occupied = bc.UPSTREAM.is_dir() and any(bc.UPSTREAM.iterdir())
    except OSError:
        occupied = True
    if occupied:
        raise bc.BundleError(f"공식 모델 코드 폴더가 있지만 고정 commit({expected[:12]})이 아닙니다: {bc.UPSTREAM}",
                             "이 폴더를 지운 뒤 설치.bat을 다시 실행하면 새로 받습니다.")
    files = load_upstream_tree(expected)
    log.info(f"공식 모델 코드를 받습니다 (github.com/{UPSTREAM_REPO}, commit {expected[:12]}, 약 20MB)...")
    archive = downloads_dir() / f"upstream-{expected[:12]}.zip"
    staging = downloads_dir() / "upstream.staging"
    for attempt in (1, 2):
        download(UPSTREAM_ZIP_URL.format(commit=expected), archive, "공식 모델 코드", log)
        try:
            unpack_upstream(archive, files, expected, staging)
            break
        except bc.BundleError:
            _remove(archive)  # 받다 만 zip일 수 있으니 한 번은 새로 받는다
            if attempt == 2:
                raise
    try:
        if bc.UPSTREAM.is_dir():
            bc.UPSTREAM.rmdir()
        bc.UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, bc.UPSTREAM)
    except OSError as exc:
        raise bc.BundleError(f"공식 모델 코드를 제자리에 두지 못했습니다: {exc}") from exc
    _remove(archive)
    log.ok(f"공식 모델 코드 받음 ({len(files)}개 파일, 파일마다 지문 확인)")
    return "fetched"


# ---------------------------------------------------------------------------
# 2. 모델 가중치
# ---------------------------------------------------------------------------

def drive_form_url(html: str) -> str | None:
    """Google Drive의 '그래도 받기' 화면에서 실제 받는 주소를 꺼낸다. 없으면(한도 초과 등) None."""
    try:
        form = re.search(r'<form[^>]*id="download-form"[^>]*action="([^"]+)"[^>]*>(.*?)</form>', html, re.S | re.I)
        if not form:
            return None
        action = form.group(1).replace("&amp;", "&")
        if urllib.parse.urlsplit(action).hostname not in ("drive.usercontent.google.com", "drive.google.com"):
            return None
        fields = dict(re.findall(r'<input[^>]*type="hidden"[^>]*name="([^"]+)"[^>]*value="([^"]*)"', form.group(2), re.I))
        if fields.get("id") != WEIGHTS_FILE_ID:
            return None
        return action + ("&" if "?" in action else "?") + urllib.parse.urlencode(fields)
    except (re.error, ValueError):
        return None


def weights_manual_hint() -> str:
    """가중치를 손으로 받는 방법."""
    return (f"브라우저로 {WEIGHTS_PAGE} 에서 multiview_lip.pt(약 304MB)를 받아 "
            r"experiments\olkavs_official\weights 폴더에 넣은 뒤 설치.bat을 다시 실행하세요. "
            "(Google Drive가 하루 받기 한도를 넘었다고 하면 몇 시간 뒤 다시 해 보세요.)")


def ensure_weights(log: Any) -> str:
    """모델 가중치가 없으면 받아 둔다. 돌려주는 값: "present" 또는 "fetched"."""
    if bc.WEIGHTS.is_file():
        return "present"  # 지문은 install.check_bundle이 확인한다
    expected = bc.core_constants()["checkpoint_sha256"]
    part = downloads_dir() / "multiview_lip.pt.part"
    log.info(f"모델 가중치를 받습니다 (공식 배포 Google Drive, 약 {WEIGHTS_BYTES / 1e6:.0f}MB)...")
    url = WEIGHTS_URL
    for attempt in (1, 2):
        try:
            download(url, part, "모델 가중치", log, expected_bytes=WEIGHTS_BYTES, reject_html=True)
            break
        except HtmlReply as reply:
            follow = drive_form_url(reply.body) if attempt == 1 else None
            if not follow:
                raise bc.BundleError("Google Drive가 가중치 파일 대신 안내 화면을 보냈습니다(받기 한도 초과일 수 있습니다).",
                                     weights_manual_hint()) from reply
            url = follow
    log.info("받은 가중치의 지문(SHA-256)을 확인합니다...")
    found = bc.sha256_file(part)
    if found != expected:
        _remove(part)
        raise bc.BundleError(f"받은 가중치의 SHA-256이 원본과 다릅니다({found[:16]}...).",
                             "설치.bat을 다시 실행하면 새로 받습니다. 계속 다르면: " + weights_manual_hint())
    try:
        bc.WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, bc.WEIGHTS)
    except OSError as exc:
        raise bc.BundleError(f"가중치를 제자리에 두지 못했습니다: {exc}") from exc
    log.ok(f"모델 가중치 받음 ({WEIGHTS_BYTES / 1e6:.0f}MB, SHA-256 일치)")
    return "fetched"


# ---------------------------------------------------------------------------
# 3. 화면
# ---------------------------------------------------------------------------

def load_prebuilt_manifest() -> dict[str, Any] | None:
    """deploy/prebuilt/manifest.json. 없으면 None.

    Raises:
        BundleError: 파일이 있는데 형식이 틀릴 때.
    """
    path = prebuilt_dir() / "manifest.json"
    if not path.is_file():
        return None
    data = bc.load_json(path, None)
    try:
        ok = (data["schema"] == PREBUILT_SCHEMA and re.fullmatch(r"[0-9a-f]{64}", data["source_sha256"]) is not None
              and all(isinstance(data["builds"][key]["files"], dict) for key in SCREEN_BUILDS)
              and isinstance(data["wasm"]["files"], dict) and data["wasm"]["url"].startswith("https://registry.npmjs.org/")
              and all(_WASM_NAME.match(name) for name in data["wasm"]["files"]))
    except (KeyError, TypeError, AttributeError):
        ok = False
    if not ok:
        raise bc.BundleError("화면 준비물 목록(deploy/prebuilt/manifest.json)이 깨졌습니다.", "저장소를 처음부터 다시 받아 주세요.")
    return data


def ensure_wasm(manifest: dict[str, Any], log: Any) -> Path:
    """MediaPipe wasm 파일(얼굴 위치 안내·웹캠 화면용)을 받아 확인한 폴더를 돌려준다."""
    info = manifest["wasm"]
    cache = downloads_dir() / f"mediapipe-wasm-{info['version']}"
    wanted: dict[str, str] = info["files"]
    if all(_file_sha256(cache / name) == sha for name, sha in wanted.items()):
        return cache
    log.info(f"화면이 쓰는 MediaPipe 파일을 받습니다 (npm {info['package']} {info['version']}, 약 20MB)...")
    archive = downloads_dir() / f"tasks-vision-{info['version']}.tgz"
    for attempt in (1, 2):
        download(info["url"], archive, "MediaPipe 파일", log)
        if integrity_matches(archive, info["integrity"]):
            break
        _remove(archive)
        if attempt == 2:
            raise bc.BundleError("받은 MediaPipe 꾸러미의 지문이 package-lock.json과 다릅니다.",
                                 "잠시 뒤 설치.bat을 다시 실행해 보세요.")
    _remove(cache)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                parts = PurePosixPath(member.name).parts
                if member.isfile() and len(parts) == 3 and parts[:2] == ("package", "wasm") and parts[2] in wanted:
                    source = bundle.extractfile(member)
                    if source is not None:
                        with source, open(cache / parts[2], "wb") as handle:
                            shutil.copyfileobj(source, handle)
    except (tarfile.TarError, OSError, EOFError) as exc:
        _remove(cache)
        raise bc.BundleError(f"MediaPipe 꾸러미를 풀지 못했습니다: {exc}") from exc
    bad = [name for name, sha in wanted.items() if _file_sha256(cache / name) != sha]
    if bad:
        _remove(cache)
        raise bc.BundleError("MediaPipe 파일이 준비물 목록과 다릅니다: " + ", ".join(bad[:3]))
    _remove(archive)
    return cache


def compose_screen(key: str, manifest: dict[str, Any], wasm: Path) -> str:
    """준비물 + frontend/public + wasm으로 빌드 폴더 하나를 만든다. 돌려주는 값: index.html의 SHA-256.

    Raises:
        BundleError: 준비물 파일이 목록과 다르거나 복사하지 못했을 때.
    """
    source = prebuilt_dir() / key
    target = bc.ROOT / "frontend" / SCREEN_BUILDS[key]
    staging = target.with_name(target.name + ".staging")
    _remove(staging)
    try:
        staging.mkdir(parents=True)
        public = bc.ROOT / "frontend" / "public"
        if public.is_dir():
            shutil.copytree(public, staging, dirs_exist_ok=True)
        for rel, sha in manifest["builds"][key]["files"].items():
            pure = PurePosixPath(rel)
            if pure.is_absolute() or ".." in pure.parts:
                raise bc.BundleError(f"화면 준비물 목록에 잘못된 경로가 있습니다: {rel}")
            item = source.joinpath(*pure.parts)
            if _file_sha256(item) != sha:
                raise bc.BundleError(f"화면 준비물 파일이 없거나 목록과 다릅니다: deploy/prebuilt/{key}/{rel}",
                                     "저장소를 처음부터 다시 받아 주세요(일부만 복사했거나 줄바꿈이 바뀐 경우입니다).")
            out = staging.joinpath(*pure.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, out)
        wasm_out = staging / "mediapipe" / "wasm"
        wasm_out.mkdir(parents=True, exist_ok=True)
        for name in manifest["wasm"]["files"]:
            shutil.copyfile(wasm / name, wasm_out / name)
        if not (staging / "index.html").is_file():
            raise bc.BundleError(f"화면 준비물에 index.html이 없습니다: deploy/prebuilt/{key}")
        _remove(target)
        os.replace(staging, target)
    except OSError as exc:
        _remove(staging)
        raise bc.BundleError(f"화면({SCREEN_BUILDS[key]})을 만들지 못했습니다: {exc}",
                             "시연 프로그램이 켜져 있으면 시연_중지.bat으로 끄고 다시 실행하세요.") from exc
    except bc.BundleError:
        _remove(staging)
        raise
    return bc.sha256_file(target / "index.html")


def ensure_screens(log: Any) -> dict[str, str]:
    """빌드한 화면(frontend/dist, dist-relay)이 없으면 저장소의 준비물로 만든다.

    직접 빌드한 화면(npm run build, 묶음에 든 화면)은 건드리지 않는다. 준비물로 만든 화면은 저장소를 새로 받아
    준비물이 바뀌었을 때만 다시 만든다.

    Returns:
        {"screen": "present"|"own"|"composed"|"missing", "screen-relay": ...}
    """
    manifest = load_prebuilt_manifest()
    state = bc.load_json(screens_state_path(), {}) or {}
    result: dict[str, str] = {}
    todo: list[str] = []
    for key, folder in SCREEN_BUILDS.items():
        index = bc.ROOT / "frontend" / folder / "index.html"
        made = state.get(key) if isinstance(state.get(key), dict) else None
        if index.is_file() and (made is None or _file_sha256(index) != made.get("index_sha256")):
            result[key] = "own"
        elif manifest is None:
            result[key] = "present" if index.is_file() else "missing"
        elif index.is_file() and made is not None and made.get("source_sha256") == manifest["source_sha256"] \
                and (index.parent / "mediapipe" / "wasm").is_dir():
            result[key] = "present"
        else:
            todo.append(key)
    if todo and manifest is not None:
        wasm = ensure_wasm(manifest, log)
        for key in todo:
            index_sha = compose_screen(key, manifest, wasm)
            state[key] = {"source_sha256": manifest["source_sha256"], "index_sha256": index_sha,
                          "made_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            result[key] = "composed"
        bc.save_json(screens_state_path(), state)
        log.ok("화면 준비 완료 (" + ", ".join(f"frontend/{SCREEN_BUILDS[key]}" for key in todo) + ")")
    return result


# ---------------------------------------------------------------------------
# 4. 병실 기준값, 5. 터널 프로그램
# ---------------------------------------------------------------------------

def ensure_thresholds(log: Any) -> str:
    """동결한 병실 기준값 파일이 없으면 저장소의 준비물을 복사한다. "present"|"copied"|"none"."""
    if bc.WARD_THRESHOLDS.exists():
        return "present"
    source = prebuilt_dir() / "ward_thresholds.json"
    if not source.is_file():
        return "none"
    checked = bc.load_ward_thresholds(source)  # 깨졌으면 BundleError
    try:
        shutil.copyfile(source, bc.WARD_THRESHOLDS)
    except OSError as exc:
        raise bc.BundleError(f"병실 기준값 파일을 복사하지 못했습니다: {exc}") from exc
    log.ok(f"병실 기준값(동결 값) 준비: {bc.describe_thresholds((checked or {}).get('values'))}")
    return "copied"


def ensure_cloudflared(log: Any, skip: bool = False) -> str:
    """터널 프로그램이 없으면 받아 둔다. 실패해도 설치는 계속한다. "present"|"fetched"|"skipped"|"failed"."""
    if bc.CLOUDFLARED.is_file():
        return "present"
    if skip or not bc.FILTER_SERVER_SCRIPT.is_file():
        return "skipped"
    part = downloads_dir() / "cloudflared.exe.part"
    try:
        log.info(f"터널 프로그램을 받습니다 (cloudflared {CLOUDFLARED_VERSION}, 약 {CLOUDFLARED_BYTES / 1e6:.0f}MB)...")
        download(CLOUDFLARED_URL, part, "터널 프로그램", log, expected_bytes=CLOUDFLARED_BYTES, attempts=3)
        if bc.sha256_file(part) != CLOUDFLARED_SHA256:
            _remove(part)
            raise bc.BundleError("받은 터널 프로그램의 SHA-256이 확인해 둔 값과 다릅니다.")
        os.replace(part, bc.CLOUDFLARED)
    except (bc.BundleError, OSError) as exc:
        message = exc.message if isinstance(exc, bc.BundleError) else str(exc)
        log.warn(f"터널 프로그램을 받지 못했습니다({message}). 다른 방식은 그대로 쓸 수 있고, 시연_실행_터널.bat만 "
                 "쓸 수 없습니다. 설치.bat을 다시 실행하면 다시 받습니다.")
        return "failed"
    log.ok(f"터널 프로그램 받음 (cloudflared {CLOUDFLARED_VERSION}, SHA-256 일치)")
    return "fetched"


def ensure_parts(log: Any, skip_tunnel: bool = False) -> dict[str, Any]:
    """빠진 것을 모두 채운다. 묶음처럼 다 들어 있으면 아무것도 받지 않는다.

    Returns:
        {"upstream", "weights", "screens", "thresholds", "cloudflared", "fetched": 받거나 만든 것이 있는지}
    Raises:
        BundleError: 꼭 필요한 것(공식 코드·가중치·화면)을 채우지 못했을 때.
    """
    result: dict[str, Any] = {"upstream": ensure_upstream(log), "weights": ensure_weights(log),
                              "screens": ensure_screens(log), "thresholds": ensure_thresholds(log),
                              "cloudflared": ensure_cloudflared(log, skip_tunnel)}
    result["fetched"] = (result["upstream"] == "fetched" or result["weights"] == "fetched"
                         or "composed" in result["screens"].values() or result["thresholds"] == "copied"
                         or result["cloudflared"] == "fetched")
    try:
        if result["fetched"] and downloads_dir().is_dir() and not any(downloads_dir().glob("*.part")):
            for leftover in downloads_dir().glob("*.staging"):
                _remove(leftover)
    except OSError:
        pass
    return result


# ---------------------------------------------------------------------------
# Visual C++ 재배포 패키지 (없을 때만, 물어본 뒤)
# ---------------------------------------------------------------------------

def ask_yes(question: str, assume_yes: bool = False) -> bool:
    """예/아니오를 묻는다. 물을 수 없는 환경(창이 없는 실행)이면 아니오로 본다."""
    if assume_yes:
        return True
    try:
        if sys.stdin is None or not sys.stdin.isatty():
            return False
        answer = input(f"  {question} [Y/n] ").strip().lower()
    except (EOFError, OSError, ValueError):
        return False
    return answer in ("", "y", "yes", "ㅛ", "예", "네")


def signed_by(path: Path, signer: str) -> bool:
    """실행 파일의 디지털 서명이 유효하고 서명한 곳 이름에 signer가 들어 있는지 (Windows PowerShell로 확인)."""
    script = ("$s = Get-AuthenticodeSignature -LiteralPath $env:SILENTTALK_SIGNED_FILE; "
              "Write-Output ($s.Status.ToString() + '|' + $s.SignerCertificate.Subject)")
    try:
        env = dict(os.environ, SILENTTALK_SIGNED_FILE=str(path))
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                             text=True, errors="replace", timeout=120, env=env,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return False
    status, _, subject = out.stdout.strip().partition("|")
    return out.returncode == 0 and status == "Valid" and signer in subject


def offer_vc_redist(log: Any, assume_yes: bool = False) -> bool:
    """Visual C++ 재배포 패키지를 Microsoft에서 받아 설치할지 묻고, 그러라고 하면 설치한다.

    Returns:
        설치 프로그램이 성공으로 끝났으면 True (부르는 쪽이 DLL을 다시 확인한다).
    """
    try:
        log.info("Microsoft Visual C++ 재배포 패키지가 없습니다. torch와 입술 추출 프로그램이 이 파일을 씁니다.")
        if not ask_yes("지금 Microsoft에서 받아(약 25MB) 설치할까요? 관리자 권한을 묻는 창이 한 번 뜹니다.", assume_yes):
            return False
        part = downloads_dir() / "vc_redist.x64.exe"
        _remove(part)
        download(bc.VC_REDIST_URL, part, "Visual C++ 재배포 패키지", log)
        if not signed_by(part, VC_REDIST_SIGNER):
            _remove(part)
            log.warn("받은 파일의 Microsoft 서명을 확인하지 못해 설치하지 않았습니다.")
            return False
        log.info("설치하는 중입니다 (1~2분, 권한 창에서 '예'를 누르세요)...")
        code = subprocess.run([str(part), "/install", "/passive", "/norestart"], timeout=900).returncode
        _remove(part)
        if code in (0, 1638, 3010):  # 성공 / 더 새 판이 이미 있음 / 성공(다시 시작 권장)
            if code == 3010:
                log.info("설치했습니다. 설치가 끝난 뒤 노트북을 한 번 다시 시작하면 좋습니다.")
            return True
        log.warn(f"Visual C++ 재배포 패키지 설치가 끝나지 않았습니다(종료 코드 {code}).")
        return False
    except (bc.BundleError, OSError, subprocess.SubprocessError) as exc:
        log.warn(f"Visual C++ 재배포 패키지를 자동으로 설치하지 못했습니다: {getattr(exc, 'message', exc)}")
        return False
