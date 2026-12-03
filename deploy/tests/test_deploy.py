"""시연 노트북 묶음 스크립트(deploy/) 단위 테스트. 네트워크·GPU·실제 서버 없이 돈다.

실행: py -3.11 -m pytest deploy/tests -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))

import bundle_common as bc  # noqa: E402
import build_bundle  # noqa: E402
import check  # noqa: E402
import fetch_parts  # noqa: E402
import git_shim  # noqa: E402
import install  # noqa: E402
import launch  # noqa: E402
import run_filter_server  # noqa: E402
import serve_frontend  # noqa: E402

SHA = "af2feda3e3ac91ff3fef2454fcee662366ce9f4b"


def _fake_repo(tmp_path: Path, head: str, refs: dict[str, str] | None = None, packed: str = "") -> Path:
    """HEAD·refs·packed-refs만 있는 가짜 저장소."""
    git_dir = tmp_path / "repo" / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text(head + "\n", encoding="utf-8")
    for name, value in (refs or {}).items():
        path = git_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value + "\n", encoding="utf-8")
    if packed:
        (git_dir / "packed-refs").write_text(packed, encoding="utf-8")
    return tmp_path / "repo"


# ---------------------------------------------------------------------------
# git 대체 명령
# ---------------------------------------------------------------------------

def test_shim_reads_loose_ref(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path, "ref: refs/heads/main", {"refs/heads/main": SHA})
    assert git_shim.read_head_commit(repo) == SHA


def test_shim_reads_packed_ref(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path, "ref: refs/heads/main",
                      packed=f"# pack-refs with: peeled fully-peeled sorted\n{SHA} refs/heads/main\n")
    assert git_shim.read_head_commit(repo) == SHA


def test_shim_reads_detached_head(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path, SHA)
    assert git_shim.read_head_commit(repo) == SHA


def test_shim_missing_ref_raises(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path, "ref: refs/heads/none")
    with pytest.raises(ValueError):
        git_shim.read_head_commit(repo)


def test_shim_main_rev_parse_and_unsupported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _fake_repo(tmp_path, SHA)
    assert git_shim.main(["-C", str(repo), "rev-parse", "HEAD"]) == 0
    assert capsys.readouterr().out.strip() == SHA
    assert git_shim.main(["-C", str(repo), "status"]) == 128
    assert git_shim.main(["-C", str(tmp_path / "nothing"), "rev-parse", "HEAD"]) == 128


def test_shim_matches_real_upstream_if_present() -> None:
    """개발 PC 작업 폴더에 upstream이 있으면 진짜 git과 같은 값을 내는지 본다(없으면 건너뜀)."""
    if not (bc.UPSTREAM / ".git").exists():
        pytest.skip("upstream 없음")
    assert git_shim.read_head_commit(bc.UPSTREAM) == bc.core_constants()["upstream_commit"]


# ---------------------------------------------------------------------------
# 공용 도구
# ---------------------------------------------------------------------------

def test_core_constants_match_known_values() -> None:
    values = bc.core_constants()
    assert values["checkpoint_sha256"] == "f41d742380af11b72f9cafe178cd59d0a9016c02f5a976145f5f7595d44326a5"
    assert values["upstream_commit"] == SHA


@pytest.mark.parametrize("info, flavor", [
    ({"present": False}, "cpu"),
    ({"present": True, "cuda": "13.3", "driver": "610.88", "compute_cap": "8.6"}, "cu128"),
    ({"present": True, "cuda": "12.8", "driver": "572.16"}, "cu128"),
    ({"present": True, "cuda": "12.6", "driver": "560.94"}, "cu128"),  # CUDA 12 하위 호환으로 시도(실패하면 CPU판)
    ({"present": True, "cuda": "12.0", "driver": "528.49"}, "cu128"),
    ({"present": True, "cuda": "11.8", "driver": "522.06"}, "cpu"),
    ({"present": True, "cuda": None, "driver": "610.88"}, "cu128"),
    ({"present": True, "cuda": None, "driver": "560.94"}, "cu128"),
    ({"present": True, "cuda": None, "driver": "516.94"}, "cpu"),
    ({"present": True, "cuda": None, "driver": None}, "cpu"),
    ({"present": True, "cuda": "13.0", "driver": "580.97", "compute_cap": "6.1", "name": "GTX 1060"}, "cpu"),
    ({"present": True, "cuda": "13.0", "driver": "580.97", "compute_cap": "7.0"}, "cu128"),
    ({"present": True, "cuda": "13.0", "driver": "580.97", "compute_cap": "12.0"}, "cu128"),
])
def test_choose_torch_flavor(info: dict, flavor: str) -> None:
    chosen, reason = bc.choose_torch_flavor(info)
    assert chosen == flavor and reason


def test_choose_torch_flavor_explains_old_gpu() -> None:
    _, reason = bc.choose_torch_flavor({"present": True, "cuda": "12.4", "compute_cap": "6.1", "name": "GTX 1050"})
    assert "GTX 1050" in reason and "6.1" in reason


def test_space_requirements_same_and_split_drives(tmp_path: Path) -> None:
    same = bc.space_requirements("cu128", tmp_path / "bundle", [tmp_path / "temp", tmp_path / "cache"])
    assert [entry["need_gb"] for entry in same.values()] == [16.0]
    assert [entry["need_gb"] for entry in bc.space_requirements("cpu", tmp_path, [tmp_path]).values()] == [10.0]
    split = bc.space_requirements("cu128", Path("D:/SilentTalk"), [tmp_path])
    if Path("D:/").exists() and tmp_path.drive.upper() != "D:":
        assert split["D:"]["need_gb"] == 8.0 and split[tmp_path.drive.upper()]["need_gb"] == 8.0


def test_space_report_uses_free_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bc, "free_gb", lambda path: 12.0)
    assert all(free >= need for _, free, need in install.space_report("cpu"))
    assert any(free < need for _, free, need in install.space_report("cu128"))


@pytest.mark.parametrize("text, disk, dll", [
    ("ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device", True, False),
    ("OSError: [WinError 112] There is not enough space on the disk", True, False),
    ('OSError: [WinError 126] Error loading "c10.dll" or one of its dependencies.', False, True),
    ("ImportError: DLL load failed while importing _framework_bindings", False, True),
    ("OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed.", False, True),
    ("ERROR: No matching distribution found for torch==2.10.0+cu128", False, False),
])
def test_error_text_classifiers(text: str, disk: bool, dll: bool) -> None:
    assert bc.text_mentions_disk_full(text) is disk
    assert bc.text_mentions_dll_problem(text) is dll


@pytest.mark.parametrize("header, version", [
    ("| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.3 |", ("13", "3")),
    ("| NVIDIA-SMI 551.86   Driver Version: 551.86   CUDA Version: 12.4 |", ("12", "4")),
])
def test_cuda_header_regex(header: str, version: tuple[str, str]) -> None:
    match = bc._CUDA_HEADER.search(header)
    assert match and (match.group(1), match.group(2)) == version


def test_parse_lock_handles_comments_and_extras(tmp_path: Path) -> None:
    lock = tmp_path / "lock.txt"
    lock.write_text("# 주석\nuvicorn[standard]==0.49.0\nPyYAML==6.0.3  # 끝 주석\n\ntorch==2.10.0+cpu\n", encoding="utf-8")
    assert bc.parse_lock(lock) == {"uvicorn": "0.49.0", "pyyaml": "6.0.3", "torch": "2.10.0+cpu"}
    lock.write_text("numpy>=1\n", encoding="utf-8")
    with pytest.raises(bc.BundleError):
        bc.parse_lock(lock)


def test_percentile_and_median() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert bc.percentile(values, 90) == 9.0
    assert bc.percentile([5.0], 90) == 5.0
    assert bc.percentile([], 90) is None
    assert bc.median(values) == 5.5
    assert bc.median([3.0, 1.0, 2.0]) == 2.0


def test_service_env_drops_lipnet_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bc, "WARD_THRESHOLDS", tmp_path / "no_thresholds.json")
    monkeypatch.setenv("LIPNET_OLKAVS_WARD_MIN_SCORE", "-9")
    monkeypatch.setenv("PYTHONPATH", "x")
    monkeypatch.setattr(bc, "GITSHIM_DIR", tmp_path / "gitshim")
    env = bc.service_env("cpu")
    assert "LIPNET_OLKAVS_WARD_MIN_SCORE" not in env and "PYTHONPATH" not in env
    assert env["LIPNET_OLKAVS_DEVICE"] == "cpu" and env["LIPNET_MODEL_BACKEND"] == "olkavs"
    (tmp_path / "gitshim").mkdir()
    (tmp_path / "gitshim" / "git.exe").write_bytes(b"x")
    assert bc.service_env()["PATH"].startswith(str(tmp_path / "gitshim"))
    assert "LIPNET_OLKAVS_DEVICE" not in bc.service_env()


def test_workers_ready_requires_startup_info() -> None:
    starting = {"model": {"roi_worker": "ready", "infer_worker": "ready", "device": None, "roi_profile": None}}
    ready = {"model": {"roi_worker": "ready", "infer_worker": "ready", "device": "cpu", "roi_profile": "p"}}
    assert not bc.workers_ready(starting)
    assert bc.workers_ready(ready)
    assert not bc.workers_ready(None)


def test_worker_states_read_as_korean() -> None:
    """서버 원래 상태(stopped/dead/ready, 'start_failed at ...')를 그대로 보이지 않는다."""
    starting = {"model": {"roi_worker": "dead", "infer_worker": "stopped", "device": None, "roi_profile": None,
                          "last_error": {"roi": None, "infer": None}}}
    assert bc.describe_workers(starting) == "입술 추출 켜는 중, 인식 대기"
    assert bc.worker_errors(starting) == {}
    broken = {"model": {"roi_worker": "ready", "infer_worker": "dead", "device": None, "roi_profile": "p",
                        "last_error": {"roi": None, "infer": "start_failed at 2026-11-10 01:02:03"}}}
    assert bc.describe_workers(broken) == "입술 추출 준비됨, 인식 시작 실패 (2026-11-10 01:02:03)"
    assert bc.worker_errors(broken) == {"infer": "시작 실패 (2026-11-10 01:02:03)"}
    assert bc.worker_error_text("weird") == "오류(weird)"
    for text in (bc.describe_workers(starting), bc.describe_workers(broken), bc.describe_workers(None)):
        assert not any(word in text for word in ("dead", "stopped", "ready", "start_failed", "{"))


def test_local_requests_skip_system_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """프록시가 설정돼 있어도 127.0.0.1 요청은 프록시를 거치지 않는다(기본 urlopen은 거친다)."""
    import http.server  # noqa: PLC0415

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - 표준 이름
            body = b'{"model_backend": "olkavs"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    try:
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # 아무도 듣지 않는 프록시
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        url = f"http://127.0.0.1:{server.server_address[1]}/health"
        with pytest.raises(OSError):
            urllib.request.build_opener().open(url, timeout=5)  # 대조군: 시스템 프록시를 쓰면 실패
        status, data, _ = bc.http_json(url, timeout=5)
        assert status == 200 and data == {"model_backend": "olkavs"}
        assert bc.http_bytes(url, timeout=5)[0] == 200
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 고정 목록 파일
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lock", [bc.LOCK_SERVER, bc.LOCK_ROI, bc.LOCK_INFER])
def test_locks_fully_pinned(lock: Path) -> None:
    pins = bc.parse_lock(lock)
    assert pins
    if lock == bc.LOCK_SERVER:
        assert pins["torch"] == "2.10.0+cpu"
        assert pins["fastapi"] and pins["uvicorn"] and pins["python-multipart"]
        lock.read_bytes().decode("ascii")  # pip가 cp949로 읽어도 깨지지 않게 ASCII만
    if lock == bc.LOCK_INFER:
        assert pins["torch"].startswith("2.10.0+")
    if lock == bc.LOCK_ROI:
        assert pins["mediapipe"] == "0.10.21"


def test_derived_requirements_drop_torch_and_comments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bc, "RUNTIME", tmp_path / "runtime")
    lock = tmp_path / "lock.txt"
    lock.write_text("# 한글 주석\nnumpy==2.3.5\ntorch==2.10.0+cu128\nPyYAML==6.0.3\n", encoding="utf-8")
    spec = install.VenvSpec(".venv-x", "x", lock, "cpu")
    path, torch_version = install._derived_requirements(spec)
    assert torch_version == "2.10.0"
    assert path.read_text(encoding="ascii").split() == ["numpy==2.3.5", "PyYAML==6.0.3"]


def test_compare_with_lock_uses_installed_torch_flavor(tmp_path: Path) -> None:
    lock = tmp_path / "lock.txt"
    lock.write_text("numpy==2.3.5\ntorch==2.10.0+cu128\n", encoding="utf-8")
    spec = install.VenvSpec(".venv-x", "x", lock, "cpu")
    assert install._compare_with_lock(spec, {"numpy": "2.3.5", "torch": "2.10.0+cpu"}) == []
    problems = install._compare_with_lock(spec, {"numpy": "2.3.4", "torch": "2.10.0+cu128"})
    assert len(problems) == 2


def test_remove_venv_refuses_other_paths(tmp_path: Path) -> None:
    with pytest.raises(bc.BundleError):
        install._remove_venv(tmp_path / ".venv-server")


def test_ensure_venv_rebuilds_venv_without_pip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """가상환경 만들기가 끊겨 파이썬만 있고 pip가 없으면 지우고 다시 만든다(pip install에서 헛돌지 않게)."""
    monkeypatch.setattr(bc, "ROOT", tmp_path)
    monkeypatch.setattr(bc, "RUNTIME", tmp_path / "runtime")
    venv = tmp_path / ".venv-server"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "Scripts" / "python.exe").write_bytes(b"x")
    (venv / "bin").mkdir()
    (venv / "bin" / "python").write_bytes(b"x")
    monkeypatch.setattr(install, "venv_is_current", lambda spec: False)
    monkeypatch.setattr(install, "_python_works", lambda python: "3.11.9")
    monkeypatch.setattr(install, "_pip_works", lambda python: False)
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], *args: object, **kwargs: object) -> None:
        calls.append(cmd)
        raise bc.BundleError("멈춤")

    monkeypatch.setattr(install, "_run", fake_run)
    spec = install.VenvSpec(".venv-server", "서버 환경", tmp_path / "lock.txt", "cpu")
    with pytest.raises(bc.BundleError, match="멈춤"):
        install.ensure_venv(spec, install.Log(tmp_path / "log.txt"), lambda: None)
    assert not venv.exists()
    assert calls and calls[0][1:3] == ["-m", "venv"]


def test_pip_failure_points_to_disk_space(tmp_path: Path) -> None:
    pip_log = tmp_path / "pip.log"
    pip_log.write_text("old run: [Errno 28] No space left on device\n", encoding="utf-8")
    since = pip_log.stat().st_size
    with open(pip_log, "a", encoding="utf-8") as handle:
        handle.write("ERROR: Could not find a version that satisfies the requirement\n")
    error = install._pip_failure("설치 실패", pip_log, since, "인터넷을 확인하세요.")
    assert "디스크" not in error.message and "인터넷" in error.hint  # 지난 실행의 기록은 보지 않는다
    with open(pip_log, "a", encoding="utf-8") as handle:
        handle.write("OSError: [Errno 28] No space left on device\n")
    error = install._pip_failure("설치 실패", pip_log, since, "인터넷을 확인하세요.")
    assert "디스크" in error.message and "pip cache purge" in error.hint


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 전용")
def test_vc_runtime_check_on_this_pc(tmp_path: Path) -> None:
    info = install.check_vc_runtime(install.Log(tmp_path / "log.txt"))
    assert info["checked"] and info["msvcp140.dll"]["path"]
    assert info["msvcp140.dll"]["version"].startswith("14.")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 전용")
def test_vc_runtime_missing_gives_download_hint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ctypes  # noqa: PLC0415

    real = ctypes.WinDLL

    def fake(name: str, *args: object, **kwargs: object) -> object:
        if name == "msvcp140.dll":
            raise OSError("[WinError 126] 지정된 모듈을 찾을 수 없습니다")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(ctypes, "WinDLL", fake)
    with pytest.raises(bc.BundleError) as caught:
        install.check_vc_runtime(install.Log(tmp_path / "log.txt"))
    assert "msvcp140.dll" in caught.value.message and bc.VC_REDIST_URL in caught.value.hint


# ---------------------------------------------------------------------------
# 묶음 만들기
# ---------------------------------------------------------------------------

def test_pick_samples_refuses_p02(tmp_path: Path) -> None:
    folder = tmp_path / "웹캠 영상 P02"
    folder.mkdir()
    with pytest.raises(bc.BundleError):
        build_bundle.pick_samples(folder)


def test_pick_samples_takes_three_p01_silent(tmp_path: Path) -> None:
    folder = tmp_path / "P01"
    folder.mkdir()
    for name in ("P01_silent_A01_1.webm", "P01_silent_A01_2.webm", "P01_silent_A02_1.webm", "P01_silent_A03_1.webm",
                 "P01_silent_A04_1.webm", "P01_voiced_A01_1.webm", "P01_none_X01_1.webm"):
        (folder / name).write_bytes(b"x")
    picked = [p.name for p in build_bundle.pick_samples(folder)]
    assert picked == ["P01_silent_A01_1.webm", "P01_silent_A03_1.webm", "P01_silent_A04_1.webm"]


def test_templates_ascii_before_chcp_and_call_deploy() -> None:
    """chcp 65001 앞 줄은 ASCII여야 한다(UTF-8 .bat이 cp949로 읽히는 동안 한글이 명령으로 잘못 해석되지 않게)."""
    for name in build_bundle.ROOT_SCRIPTS:
        text = (DEPLOY / "templates" / name).read_text(encoding="utf-8")
        head, sep, _ = text.partition("chcp 65001")
        assert sep, name
        head.encode("ascii")
        assert "deploy\\" in text and "%~dp0" in text


def test_build_bundle_lists_existing_deploy_files() -> None:
    for name in build_bundle.DEPLOY_FILES:
        assert (DEPLOY / name).is_file(), name


# ---------------------------------------------------------------------------
# 화면 서버
# ---------------------------------------------------------------------------

def test_serve_frontend_mime_and_listing(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text('<div id="root"></div>', encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "assets" / "m.wasm").write_bytes(b"\0asm")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    from functools import partial

    server = serve_frontend.Server(("127.0.0.1", 0), partial(serve_frontend.DistHandler, directory=str(dist)))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    try:
        def get(path: str) -> tuple[int, str, bytes]:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
                    return response.status, response.headers.get("Content-Type", ""), response.read()
            except urllib.error.HTTPError as exc:
                return exc.code, "", b""

        status, kind, body = get("/")
        assert status == 200 and "text/html" in kind and b'id="root"' in body
        assert get("/assets/app.js")[1].startswith("text/javascript")
        assert get("/assets/m.wasm")[1] == "application/wasm"
        assert get("/assets/")[0] == 404
        assert get("/../secret.txt")[0] == 404
        with pytest.raises(OSError):
            serve_frontend.Server(("127.0.0.1", port), partial(serve_frontend.DistHandler, directory=str(dist)))
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 점검·실행
# ---------------------------------------------------------------------------

def test_multipart_body_has_fields() -> None:
    body, content_type = check._multipart({"phrase_set": "ward"}, "file", "a.webm", b"DATA", "video/webm")
    boundary = content_type.split("boundary=")[1]
    assert body.startswith(f"--{boundary}\r\n".encode()) and body.endswith(f"--{boundary}--\r\n".encode())
    assert b'name="phrase_set"\r\n\r\nward\r\n' in body
    assert b'filename="a.webm"\r\nContent-Type: video/webm\r\n\r\nDATA\r\n' in body


def test_scan_dist_classifies_hosts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    (dist / "assets" / "a.js").write_text(
        'a="http://www.w3.org/2000/svg";b="http://localhost:8000";'
        'c="https://storage.googleapis.com/mediapipe-models/face_landmarker/x.task";', encoding="utf-8")
    monkeypatch.setattr(bc, "FRONTEND_DIST", dist)
    report = check.Report()
    check.scan_dist(report)
    scan = report.data["dist_scan"]
    assert set(scan["doc_hosts"]) == {"www.w3.org"}
    assert set(scan["load_hosts"]) == {"storage.googleapis.com"}
    assert report.count("주의") == 0 and report.count("실패") == 0 and report.count("통과") == 1
    (dist / "assets" / "b.js").write_text(
        'fetch("https://fonts.googleapis.com/css");x="https://bugzil.la/1328882";y="https://example.org/m.wasm"',
        encoding="utf-8")
    report = check.Report()
    check.scan_dist(report)
    assert report.count("주의") == 2  # fonts.googleapis.com, example.org/m.wasm (bugzil.la는 설명 주소)
    assert "bugzil.la" in report.data["dist_scan"]["doc_hosts"]


def test_select_sample_clips_refuses_p02(tmp_path: Path) -> None:
    sealed = tmp_path / "웹캠 영상 P02"
    sealed.mkdir()
    (sealed / "P02_silent_A01_1.webm").write_bytes(b"x")
    clips, refused = check.select_sample_clips(sealed)
    assert clips == [] and refused
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "P01_silent_A01_1.webm").write_bytes(b"x")
    (mixed / "p02_silent_A02_1.mp4").write_bytes(b"x")
    clips, refused = check.select_sample_clips(mixed)
    assert clips == [] and "p02_silent_A02_1.mp4" in refused
    (mixed / "p02_silent_A02_1.mp4").unlink()
    (mixed / "notes.json").write_text("{}", encoding="utf-8")
    clips, refused = check.select_sample_clips(mixed)
    assert [p.name for p in clips] == ["P01_silent_A01_1.webm"] and refused is None


def test_latency_check_reports_p02_refusal(tmp_path: Path) -> None:
    sealed = tmp_path / "P02"
    sealed.mkdir()
    (sealed / "P02_silent_A01_1.webm").write_bytes(b"x")
    report = check.Report()
    args = check.argparse.Namespace(samples=str(sealed), ward_runs=7, sentence_runs=3, timeout=5.0)
    check.latency_check(report, args, health_ok=True)  # 서버로 보내기 전에 멈춘다(서버 없이도 통과)
    assert report.count("실패") == 1 and "latency_runs" not in report.data


def test_manual_checklist_mentions_audio_output_and_wifi(capsys: pytest.CaptureFixture[str]) -> None:
    report = check.Report()
    check.manual_checklist(report)
    items = " ".join(report.data["manual_checklist"])
    assert "출력 장치" in items and "Wi-Fi만" in items and "블루투스" in items


def test_start_lock_blocks_second_launcher(tmp_path: Path) -> None:
    import subprocess  # noqa: PLC0415

    lock = tmp_path / "launch.lock"
    assert launch.acquire_start_lock(lock)
    launch.release_start_lock(lock)
    assert not lock.exists()
    lock.write_text(str(os.getppid()), encoding="ascii")  # 살아 있는 다른 실행기(부모 프로세스)
    assert not launch.acquire_start_lock(lock)
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    lock.write_text(done.stdout.strip(), encoding="ascii")  # 이미 끝난 실행기 → 무시하고 잡는다
    assert launch.acquire_start_lock(lock)
    assert lock.read_text(encoding="ascii") == str(os.getpid())
    launch.release_start_lock(lock)
    assert launch._pid_alive(os.getpid()) and not launch._pid_alive(int(done.stdout.strip()))


def test_browser_particles() -> None:
    assert launch.BROWSER_PARTICLES["Chrome"] == ("Chrome으로", "Chrome을")
    assert launch.BROWSER_PARTICLES["Edge"] == ("Edge로", "Edge를")


def test_open_windows_opens_home_screen(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert bc.HOME_URL == f"{bc.APP_ORIGIN}/", "첫 화면은 해시 없는 주소다(환자·간호사 화면과 같은 주소)"
    opened: list[list[str]] = []
    monkeypatch.setattr(launch, "find_browser", lambda prefer: ("Chrome", "C:/chrome.exe"))
    monkeypatch.setattr(launch.subprocess, "Popen", lambda args, **kwargs: opened.append(list(args)))
    assert launch.open_windows("auto")
    assert opened == [["C:/chrome.exe", "--new-window", bc.HOME_URL]], "첫 화면 창 하나만 연다"
    assert "첫 화면을 열었습니다" in capsys.readouterr().out

    def refuse(args: list[str], **kwargs: object) -> None:
        raise OSError("막힘")

    monkeypatch.setattr(launch.subprocess, "Popen", refuse)
    assert not launch.open_windows("auto")
    assert "첫 화면 주소를 직접 여세요" in capsys.readouterr().out
    monkeypatch.setattr(launch, "find_browser", lambda prefer: None)
    assert not launch.open_windows("auto")


def test_is_ours_matches_only_this_bundle() -> None:
    ours = f'cmd.exe /s /k "title X && "C:\\py.exe" "{bc.DEPLOY / "run_server.py"}""'
    assert launch._is_ours(ours)
    assert not launch._is_ours('"C:\\other\\deploy\\run_server.py"')
    assert not launch._is_ours(f'"{bc.DEPLOY / "check.py"}"')


def test_check_report_json_serializable() -> None:
    report = check.Report()
    report.add("통과", "a")
    report.add("주의", "b")
    json.dumps(report.data | {"items": report.items}, ensure_ascii=False)
    assert report.count("통과") == 1 and report.count("주의") == 1


def test_windows_name_reports_11_for_new_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    import platform  # noqa: PLC0415

    monkeypatch.setattr(platform, "release", lambda: "10")
    monkeypatch.setattr(platform, "version", lambda: "10.0.22631")
    assert bc.windows_name() == "Windows 11 (빌드 22631)"
    monkeypatch.setattr(platform, "version", lambda: "10.0.19045")
    assert bc.windows_name() == "Windows 10 (빌드 19045)"


def test_remove_old_bundle_handles_read_only_git_objects(tmp_path: Path) -> None:
    """upstream/.git의 객체 파일은 읽기 전용이다. --force가 반쯤 지운 채 멈추지 않아야 한다."""
    import stat  # noqa: PLC0415

    bundle = tmp_path / "SilentTalk"
    objects = bundle / "experiments" / "olkavs_official" / "upstream" / ".git" / "objects" / "ab"
    objects.mkdir(parents=True)
    packed = objects / "cdef"
    packed.write_bytes(b"x")
    os.chmod(packed, stat.S_IREAD)
    (bundle / "deploy").mkdir()
    (bundle / "deploy" / bc.MANIFEST_NAME).write_text("{}", encoding="utf-8")
    build_bundle.remove_old_bundle(bundle)
    assert not bundle.exists() and not (tmp_path / "SilentTalk.removing").exists()


def test_remove_old_bundle_refuses_unknown_folder_and_clears_leftover(tmp_path: Path) -> None:
    bundle = tmp_path / "SilentTalk"
    bundle.mkdir()
    (bundle / "mine.txt").write_text("x", encoding="utf-8")
    with pytest.raises(bc.BundleError):
        build_bundle.remove_old_bundle(bundle)
    assert (bundle / "mine.txt").is_file()
    leftover = tmp_path / "SilentTalk.removing"
    (leftover / "backend").mkdir(parents=True)
    (bundle / "mine.txt").unlink()
    bundle.rmdir()
    build_bundle.remove_old_bundle(bundle)  # 지난번에 지우다 멈춘 폴더만 치운다
    assert not leftover.exists()


# ---------------------------------------------------------------------------
# 동결 병실 기준값 (build_bundle --freeze → deploy/ward_thresholds.json → service_env·시연 점검)
# ---------------------------------------------------------------------------

THRESHOLD_VALUES = {"min_margin": 0.45, "min_score": -3.3, "possible_min_score": -3.6, "enroll_max_distance": None}


def _write_thresholds(path: Path, values: dict | None = None, **override: object) -> Path:
    """묶음 기준값 파일을 쓴다 (override로 일부러 틀린 값)."""
    doc = bc.ward_thresholds_doc(values or THRESHOLD_VALUES, {"kind": "freeze", "freeze_path": "x/freeze.json"})
    doc.update(override)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_service_env_applies_bundle_thresholds_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """묶음 기준값 파일이 있으면 LIPNET_OLKAVS_WARD_* 4개만 그 값으로 넣고, 다른 LIPNET_* 값은 여전히 지운다."""
    monkeypatch.setattr(bc, "WARD_THRESHOLDS", _write_thresholds(tmp_path / "ward_thresholds.json"))
    monkeypatch.setattr(bc, "GITSHIM_DIR", tmp_path / "gitshim")
    monkeypatch.setenv("LIPNET_OLKAVS_WARD_MIN_SCORE", "-9")
    monkeypatch.setenv("LIPNET_WARD_PROFILE_DIR", "C:/elsewhere")
    env = bc.service_env()
    assert env["LIPNET_OLKAVS_WARD_MIN_MARGIN"] == "0.45" and env["LIPNET_OLKAVS_WARD_MIN_SCORE"] == "-3.3"
    assert env["LIPNET_OLKAVS_WARD_POSSIBLE_MIN_SCORE"] == "-3.6"
    assert env["LIPNET_OLKAVS_WARD_ENROLL_MAX_DISTANCE"] == "none"  # 서버는 'none'을 '등록 거리 안 씀'으로 읽는다
    assert "LIPNET_WARD_PROFILE_DIR" not in env
    monkeypatch.setattr(bc, "WARD_THRESHOLDS", tmp_path / "missing.json")
    assert not any(k.startswith("LIPNET_OLKAVS_WARD_") for k in bc.service_env())  # 파일이 없으면 코드 기본값


def test_service_env_values_are_accepted_by_server_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """묶음이 넣는 환경 변수 문자열을 서버 config.py가 같은 값으로 읽는다."""
    import subprocess  # noqa: PLC0415

    monkeypatch.setattr(bc, "WARD_THRESHOLDS", _write_thresholds(tmp_path / "ward_thresholds.json"))
    env = {k: v for k, v in bc.service_env().items() if k.startswith("LIPNET_OLKAVS_WARD_")}
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import config; "
            "print(json.dumps(config.ward_rule()))")
    base = {k: v for k, v in os.environ.items() if not k.upper().startswith("LIPNET_")}
    out = subprocess.run([sys.executable, "-c", code, str(bc.BACKEND)], capture_output=True, text=True,
                         env={**base, **env}, timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == THRESHOLD_VALUES


@pytest.mark.parametrize("override, values", [
    ({"schema": "other"}, None),
    ({"env": {"LIPNET_OLKAVS_WARD_MIN_MARGIN": "9"}}, None),
    ({}, {**THRESHOLD_VALUES, "min_score": 0.5}),
])
def test_load_ward_thresholds_rejects_bad_files(tmp_path: Path, override: dict, values: dict | None) -> None:
    path = tmp_path / "ward_thresholds.json"
    if values is not None:
        path.write_text(json.dumps({"schema": bc.WARD_THRESHOLDS_SCHEMA, "values": values}), encoding="utf-8")
    else:
        _write_thresholds(path, **override)
    with pytest.raises(bc.BundleError):
        bc.load_ward_thresholds(path)
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(bc.BundleError):
        bc.load_ward_thresholds(path)
    assert bc.load_ward_thresholds(tmp_path / "none.json") is None


def test_ward_thresholds_doc_checks_ranges() -> None:
    with pytest.raises(bc.BundleError):
        bc.ward_thresholds_doc({**THRESHOLD_VALUES, "min_margin": None}, {})  # M·S는 비울 수 없다
    with pytest.raises(bc.BundleError):
        bc.ward_thresholds_doc({**THRESHOLD_VALUES, "enroll_max_distance": 0.0}, {})
    with pytest.raises(bc.BundleError):
        bc.ward_thresholds_doc({**THRESHOLD_VALUES, "possible_min_score": float("nan")}, {})
    doc = bc.ward_thresholds_doc({**THRESHOLD_VALUES, "enroll_max_distance": 0.25}, {"kind": "freeze"})
    assert doc["env"]["LIPNET_OLKAVS_WARD_ENROLL_MAX_DISTANCE"] == "0.25"


def test_thresholds_problems_compares_health_with_bundle() -> None:
    assert bc.thresholds_problems(dict(THRESHOLD_VALUES), THRESHOLD_VALUES) == []
    assert bc.thresholds_problems({**THRESHOLD_VALUES, "min_score": -3.3 + 1e-12}, THRESHOLD_VALUES) == []
    assert len(bc.thresholds_problems({**THRESHOLD_VALUES, "enroll_max_distance": 0.27}, THRESHOLD_VALUES)) == 1
    assert len(bc.thresholds_problems({**THRESHOLD_VALUES, "possible_min_score": None}, THRESHOLD_VALUES)) == 1
    assert len(bc.thresholds_problems({**THRESHOLD_VALUES, "min_margin": "0.45"}, THRESHOLD_VALUES)) == 1
    assert bc.thresholds_problems(None, THRESHOLD_VALUES)  # 옛 서버(thresholds 없음)


def test_check_reports_threshold_mismatch_and_enroll_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bc, "WARD_THRESHOLDS", _write_thresholds(tmp_path / "ward_thresholds.json"))
    ok = check.Report()
    check.ward_thresholds_status(ok, {"thresholds": dict(THRESHOLD_VALUES), "enroll": {"profile_dir_writable": True}})
    assert [i["level"] for i in ok.items] == ["통과", "통과"]
    bad = check.Report()
    check.ward_thresholds_status(bad, {"thresholds": {**THRESHOLD_VALUES, "enroll_max_distance": 0.27},
                                       "enroll": {"profile_dir_writable": False}})
    assert [i["level"] for i in bad.items] == ["실패", "실패"]
    monkeypatch.setattr(bc, "WARD_THRESHOLDS", tmp_path / "missing.json")
    none = check.Report()
    check.ward_thresholds_status(none, {"thresholds": dict(THRESHOLD_VALUES)})
    assert [i["level"] for i in none.items] == ["주의", "주의"]  # 동결 값 없는 묶음, 옛 서버(등록 상태 없음)


def test_check_reports_custom_lists_folder() -> None:
    """/health custom_lists: 쓸 수 있으면 통과, 못 쓰면 실패, 내 목록 기능이 없는 옛 서버는 주의(묶음을 다시 만들라고 안내)."""
    ok = check.Report()
    check.custom_lists_status(ok, {"custom_lists": {"enabled": True, "dir_writable": True, "count": 2}})
    assert [i["level"] for i in ok.items] == ["통과"] and "2개" in ok.items[0]["text"]
    bad = check.Report()
    check.custom_lists_status(bad, {"custom_lists": {"enabled": True, "dir_writable": False, "count": 0}})
    assert [i["level"] for i in bad.items] == ["실패"] and "ward_lists" in bad.items[0]["text"]
    old = check.Report()
    check.custom_lists_status(old, {"enroll": {"profile_dir_writable": True}})
    assert [i["level"] for i in old.items] == ["주의"] and "다시 만들어" in old.items[0]["text"]


def test_untracked_code_paths_reads_porcelain_z(monkeypatch: pytest.MonkeyPatch) -> None:
    out = "?? backend/api/new.py\0 M backend/old.py\0R  scripts/a.py\0scripts/b.py\0?? frontend/src/x.js\0"
    monkeypatch.setattr(build_bundle, "git", lambda *args: out)
    assert build_bundle.untracked_code_paths() == ["backend/api/new.py", "frontend/src/x.js"]


def _valid_freeze(status: str = "frozen") -> dict:
    """validate_freeze를 통과하는 최소 병실 동결 파일 (합성 값, 사람 자료 없음)."""
    if str(bc.ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(bc.ROOT / "scripts"))
    from ward_tools import common  # noqa: PLC0415

    values = {"min_margin": 0.45, "min_score": -3.3, "possible_min_score": -3.6, "enroll_max_distance": 0.25}
    ids = [f"W{i:02d}" for i in range(1, 21)]
    return {
        "schema": common.FREEZE_SCHEMA, "status": status, "phrase_set": "ward",
        "commands": {"ids": ids, "emergency_ids": ["W02", "W03", "W04", "W10"], "sha256": "a" * 64},
        "full_list": {"min_margin": 0.45, "min_score": -3.3, "env": common.server_env(values)},
        "decision_rule": {"possible_ranks": 2, "possible_min_score": -3.6, "floor_implemented_in_ui": True},
        "enrollment": {"max_distance": 0.25, "template": common.SERVICE_TEMPLATE, "feature": common.FEATURE_NAME,
                       "distance": common.DISTANCE_NAME, "unbounded": False, "source": "service"},
        "data": {"rows_files": [{"path": "rows/P01.json", "sha256": "b" * 64, "participants": ["P01"],
                                 "sessions": ["ward_tune"]}]},
        "code": {"files": {"scripts/ward_tools/metrics.py": "c" * 64}},
        "sealed_check": {"sealed_data_read": False},
    }


def _git(repo: Path, *args: str) -> str:
    """시험용 저장소 git (작성자는 이 명령에만 준다, 설정 파일은 바꾸지 않는다)."""
    import subprocess  # noqa: PLC0415

    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test",
                           "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def test_freeze_thresholds_reads_committed_freeze(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "exp").mkdir(parents=True)
    _git(repo, "init", "-q")
    freeze = repo / "exp" / "freeze.json"
    freeze.write_text(json.dumps(_valid_freeze()), encoding="utf-8")
    draft = repo / "exp" / "draft.json"
    draft.write_text(json.dumps(_valid_freeze("draft")), encoding="utf-8")
    _git(repo, "add", "exp")
    _git(repo, "commit", "-q", "-m", "freeze")
    commit = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(build_bundle, "REPO", repo)
    doc = build_bundle.freeze_thresholds(str(freeze), commit)
    assert doc["values"] == {"min_margin": 0.45, "min_score": -3.3, "possible_min_score": -3.6, "enroll_max_distance": 0.25}
    assert doc["source"]["freeze_path"] == "exp/freeze.json" and doc["source"]["freeze_commit"] == commit
    assert doc["env"]["LIPNET_OLKAVS_WARD_ENROLL_MAX_DISTANCE"] == "0.25"
    with pytest.raises(bc.BundleError) as info:
        build_bundle.freeze_thresholds(str(draft), commit)  # 초안은 묶지 않는다
    assert "frozen" in info.value.hint
    freeze.write_text(json.dumps({**_valid_freeze(), "note": "edited"}), encoding="utf-8")
    with pytest.raises(bc.BundleError, match="수정"):
        build_bundle.freeze_thresholds(str(freeze), commit)  # 커밋 뒤 고친 동결 파일
    untracked = repo / "exp" / "new.json"
    untracked.write_text(json.dumps(_valid_freeze()), encoding="utf-8")
    with pytest.raises(bc.BundleError, match="커밋"):
        build_bundle.freeze_thresholds(str(untracked), commit)  # 커밋하지 않은 동결 파일
    with pytest.raises(bc.BundleError, match="저장소 밖"):
        build_bundle.freeze_thresholds(str(tmp_path / "outside.json"), commit)


# ---------------------------------------------------------------------------
# 거르기 서버 (server/): 묶음에 넣기, 노트북 실행 방식
# ---------------------------------------------------------------------------

def test_bundle_includes_filter_server_paths_and_launchers() -> None:
    assert "server" in build_bundle.ARCHIVE_PATHS, "거르기 서버 폴더를 묶음에 넣는다"
    assert "server" in build_bundle.CODE_DIRS, "커밋하지 않은 새 서버 파일이 있으면 묶음을 거부한다"
    assert "run_filter_server.py" in build_bundle.DEPLOY_FILES
    modes = {"시연_실행_거르기서버.bat": "filter", "시연_실행_터널.bat": "tunnel", "시연_실행_다른기기.bat": "lan"}
    for name, mode in modes.items():
        assert name in build_bundle.ROOT_SCRIPTS
        raw = (DEPLOY / "templates" / name).read_bytes()
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), f"{name}: CRLF 줄바꿈"
        text = raw.decode("utf-8")
        assert f'"%~dp0deploy\\launch.py" --mode {mode} %*' in text
    plain = (DEPLOY / "templates" / "시연_실행.bat").read_text(encoding="utf-8")
    assert "--mode" not in plain, "시연_실행.bat은 원래 서버를 켠다"
    assert (bc.ROOT / "server" / "server.py").is_file() and (bc.ROOT / "frontend" / ".env.relay").is_file()
    package = json.loads((bc.ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert "dist-relay" in package["scripts"]["build:relay"]
    assert not (bc.ROOT / "frontend" / ".env.production").exists(), "보통 빌드(dist)는 http://localhost:8000 을 불러야 한다"


def test_filter_server_argv_per_mode() -> None:
    script = str(bc.FILTER_SERVER_SCRIPT)
    assert run_filter_server.server_argv("filter", 8000) == [script, "--port", "8000"]
    assert run_filter_server.server_argv("tunnel", 8000) == [script, "--port", "8000", "--tunnel"]
    assert run_filter_server.server_argv("lan", 8123) == [script, "--port", "8123", "--lan"]
    with pytest.raises(ValueError):
        run_filter_server.server_argv("normal", 8000)
    assert set(run_filter_server.FILTER_MODES) == set(bc.SERVER_MODES) - {"normal"}
    assert set(bc.SERVER_MODE_KO) == set(bc.SERVER_MODES)


def test_launch_window_command_and_filter_script_is_ours() -> None:
    python, script = Path("C:/SilentTalk/.venv-server/Scripts/python.exe"), bc.DEPLOY / launch.FILTER_SCRIPT
    plain = launch.window_command("Silent Talk 서버", python, bc.DEPLOY / launch.SERVER_SCRIPT)
    assert plain == f'cmd.exe /s /k "title Silent Talk 서버 && "{python}" "{bc.DEPLOY / launch.SERVER_SCRIPT}""'
    command = launch.window_command("Silent Talk 서버", python, script, ("--mode", "tunnel"))
    assert command.endswith(f'"{script}" --mode tunnel"')
    assert launch._is_ours(command), "시연_중지.bat이 거르기 서버도 끈다"
    assert launch.FILTER_SCRIPT in launch.OUR_SCRIPTS and launch.FILTER_SCRIPT in launch.SERVER_SCRIPTS
    for bad in ('a b', 'x"y', "&calc", ""):
        with pytest.raises(ValueError):
            launch.window_command("t", python, script, (bad,))


def test_filter_mode_problem_explains_missing_parts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert launch.filter_mode_problem("normal") is None
    monkeypatch.setattr(bc, "FILTER_SERVER_SCRIPT", tmp_path / "server" / "server.py")
    monkeypatch.setattr(bc, "FRONTEND_DIST_RELAY", tmp_path / "frontend" / "dist-relay")
    message, hint = launch.filter_mode_problem("filter")
    assert "거르기 서버" in message and "시연_실행.bat" in hint
    bc.FILTER_SERVER_SCRIPT.parent.mkdir(parents=True)
    bc.FILTER_SERVER_SCRIPT.write_text("", encoding="utf-8")
    assert launch.filter_mode_problem("filter") is None, "이 PC만 쓰는 방식은 다른 기기용 화면이 없어도 된다"
    for mode in ("tunnel", "lan"):
        assert "dist-relay" in launch.filter_mode_problem(mode)[0]
    bc.FRONTEND_DIST_RELAY.mkdir(parents=True)
    (bc.FRONTEND_DIST_RELAY / "index.html").write_text("<html></html>", encoding="utf-8")
    assert launch.filter_mode_problem("tunnel") is None and launch.filter_mode_problem("lan") is None


def test_running_server_mode_and_nurse_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    replies: dict[str, tuple] = {}
    monkeypatch.setattr(bc, "http_json", lambda url, timeout=3.0, headers=None: replies.get(url, (None, None, {})))
    assert bc.running_server_mode() is None and bc.nurse_urls() == []
    replies[bc.HEALTH_URL] = (200, {"model_backend": "olkavs"}, {})
    replies[bc.RELAY_INFO_URL] = (404, {"detail": "Not Found"}, {})
    assert bc.running_server_mode() == "normal", "원래 서버에는 중계 안내 주소가 없다"
    relay = {"relay": True, "lan": False, "tunnel": False}
    replies[bc.RELAY_INFO_URL] = (200, relay, {})
    assert bc.running_server_mode() == "filter" and bc.nurse_urls() == []
    relay.update(lan=True, nurse_urls=["http://192.168.0.7:8000/?relay_code=123456#nurse", 5])
    assert bc.running_server_mode() == "lan"
    assert bc.nurse_urls() == ["http://192.168.0.7:8000/?relay_code=123456#nurse"]
    relay.update(tunnel=True)
    assert bc.running_server_mode() == "tunnel"


def test_print_nurse_urls_tells_what_to_do(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    url = "https://demo.trycloudflare.com/?relay_code=abc#nurse"
    monkeypatch.setattr(bc, "nurse_urls", lambda: [url])
    launch.print_nurse_urls("tunnel", wait=0)
    out = capsys.readouterr().out
    assert url in out and "시연_중지.bat" in out
    monkeypatch.setattr(bc, "nurse_urls", lambda: [])
    monkeypatch.setattr(bc, "CLOUDFLARED", tmp_path / "cloudflared.exe")
    launch.print_nurse_urls("tunnel", wait=0)
    out = capsys.readouterr().out
    assert "터널 주소를 아직 받지 못했습니다" in out and "cloudflared.exe" in out
    launch.print_nurse_urls("lan", wait=0)
    assert "와이파이" in capsys.readouterr().out


def test_copy_cloudflared_records_hash_and_known_version(tmp_path: Path) -> None:
    bundle = tmp_path / "SilentTalk"
    assert build_bundle.copy_cloudflared(bundle, tmp_path / "missing.exe") is None, "없으면 넣지 않는다(터널 방식만 불가)"
    source = tmp_path / "cloudflared.exe"
    source.write_bytes(b"not the real program")
    info = build_bundle.copy_cloudflared(bundle, source)
    assert (bundle / "server" / "cloudflared.exe").read_bytes() == b"not the real program"
    assert info["version"] is None and info["sha256"] == bc.sha256_file(source), "모르는 파일은 판 이름 없이 기록한다"
    assert all(len(key) == 64 for key in build_bundle.CLOUDFLARED_KNOWN_SHA256)


def test_check_reports_server_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    source = (DEPLOY / "check.py").read_text(encoding="utf-8")
    assert "bc.running_server_mode()" in source and 'report.data["server_mode"]' in source
    install_source = (DEPLOY / "install.py").read_text(encoding="utf-8")
    assert "bc.FILTER_SERVER_SCRIPT.is_file()" in install_source and "bc.CLOUDFLARED.is_file()" in install_source


# ---------------------------------------------------------------------------
# 깃허브에서 받은 폴더: 빠진 것 받아 채우기 (fetch_parts.py), 저장소에 넣어 둔 준비물 (deploy/prebuilt)
# ---------------------------------------------------------------------------

class _Log:
    """설치 기록기 대역: 줄을 모아 둔다."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def _add(self, text: str) -> None:
        self.lines.append(text)

    ok = info = warn = write = _add


def _point_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """bundle_common의 경로를 임시 폴더로 돌린다."""
    monkeypatch.setattr(bc, "ROOT", root)
    monkeypatch.setattr(bc, "DEPLOY", root / "deploy")
    monkeypatch.setattr(bc, "RUNTIME", root / "deploy" / "runtime")
    monkeypatch.setattr(bc, "UPSTREAM", root / "experiments" / "olkavs_official" / "upstream")
    monkeypatch.setattr(bc, "WEIGHTS", root / "experiments" / "olkavs_official" / "weights" / "multiview_lip.pt")
    monkeypatch.setattr(bc, "WARD_THRESHOLDS", root / "deploy" / "ward_thresholds.json")
    monkeypatch.setattr(bc, "FILTER_SERVER_SCRIPT", root / "server" / "server.py")
    monkeypatch.setattr(bc, "CLOUDFLARED", root / "server" / "cloudflared.exe")
    (root / "deploy").mkdir(parents=True, exist_ok=True)


def test_prebuilt_screens_match_frontend_source() -> None:
    manifest = fetch_parts.load_prebuilt_manifest()
    assert manifest is not None, "deploy/prebuilt/manifest.json 이 저장소에 있어야 깃허브에서 받아 바로 설치된다"
    assert manifest["source_sha256"] == fetch_parts.screen_source_sha256(), (
        "화면 원본(frontend/src 등)이 준비물과 다릅니다. 커밋한 뒤 py -3.11 deploy/build_prebuilt.py 를 다시 돌려 "
        "deploy/prebuilt 를 함께 커밋하세요.")
    assert manifest["source_dirty"] is False
    for key in fetch_parts.SCREEN_BUILDS:
        files = manifest["builds"][key]["files"]
        folder = fetch_parts.prebuilt_dir() / key
        on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        assert on_disk == set(files), f"{key}: 준비물 폴더와 목록이 같아야 한다"
        for rel, sha in files.items():
            assert bc.sha256_file(folder / rel) == sha, f"{key}/{rel}"
            assert not rel.startswith("mediapipe/") and not rel.startswith("models/"), "큰 파일은 저장소에 넣지 않는다"
        html = (folder / "index.html").read_text(encoding="utf-8")
        assets = [rel for rel in files if rel.startswith("assets/")]
        assert assets and all(rel in html for rel in assets if rel.endswith((".js", ".css")))
    lock = json.loads((bc.ROOT / "frontend" / "package-lock.json").read_text(encoding="utf-8"))
    entry = lock["packages"]["node_modules/@mediapipe/tasks-vision"]
    assert (manifest["wasm"]["version"], manifest["wasm"]["url"], manifest["wasm"]["integrity"]) == (
        entry["version"], entry["resolved"], entry["integrity"])
    attrs = (bc.ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "deploy/prebuilt/** -text" in attrs and "*.bat -text" in attrs and "*.cmd -text" in attrs


def test_screen_source_hash_ignores_line_endings(tmp_path: Path) -> None:
    for name, eol in (("a", b"\n"), ("b", b"\r\n")):
        src = tmp_path / name / "frontend" / "src"
        src.mkdir(parents=True)
        (src / "main.jsx").write_bytes(b"one" + eol + b"two" + eol)
        (src / "bin.dat").write_bytes(b"\x00\r\n")
        (tmp_path / name / "frontend" / "index.html").write_bytes(b"<html>" + eol)
    first, second = (fetch_parts.screen_source_sha256(tmp_path / name) for name in ("a", "b"))
    assert first == second, "깃허브 zip(LF)과 Windows에서 받은 저장소(CRLF)의 지문이 같아야 한다"
    (tmp_path / "b" / "frontend" / "src" / "main.jsx").write_bytes(b"one\ntwo!\n")
    assert fetch_parts.screen_source_sha256(tmp_path / "b") != first


def test_prebuilt_thresholds_are_the_frozen_values() -> None:
    doc = bc.load_ward_thresholds(fetch_parts.prebuilt_dir() / "ward_thresholds.json")
    assert doc is not None
    assert doc["values"] == {"min_margin": 0.7, "min_score": -2.9, "possible_min_score": None, "enroll_max_distance": 0.26}
    assert doc["source"]["kind"] == "freeze" and doc["source"]["freeze_path"] == "docs/병실명령_동결_2026-11-10.json"


def test_upstream_tree_matches_pinned_commit() -> None:
    expected = bc.core_constants()["upstream_commit"]
    files = fetch_parts.load_upstream_tree(expected)
    assert len(files) == 59 and "configs/v_inference.yaml" in files
    with pytest.raises(bc.BundleError):
        fetch_parts.load_upstream_tree("0" * 40)
    assert fetch_parts.git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert fetch_parts.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert fetch_parts.UPSTREAM_ZIP_URL.format(commit=expected).startswith(
        "https://github.com/IIP-Sogang/olkavs-avspeech/archive/")


def _upstream_zip(path: Path, files: dict[str, bytes]) -> None:
    import zipfile  # noqa: PLC0415

    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("olkavs-avspeech-" + SHA + "/", "")
        for name, data in files.items():
            bundle.writestr("olkavs-avspeech-" + SHA + "/" + name, data)


def test_ensure_upstream_unpacks_only_verified_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _point_root(monkeypatch, tmp_path)
    monkeypatch.setattr(bc, "core_constants", lambda root=None: {"upstream_commit": SHA, "checkpoint_sha256": "0" * 64})
    good = {"configs/v_inference.yaml": b"a: 1\n", "avsr/model.py": b"print(1)\n"}
    bc.save_json(fetch_parts.upstream_tree_path(), {
        "schema": fetch_parts.UPSTREAM_TREE_SCHEMA, "commit": SHA,
        "files": {name: fetch_parts.git_blob_sha1(data) for name, data in good.items()}})
    served: dict[str, bytes] = dict(good)
    calls: list[str] = []

    def fake_download(url: str, part: Path, label: str, log: object, **kwargs: object) -> Path:
        calls.append(url)
        part.parent.mkdir(parents=True, exist_ok=True)
        _upstream_zip(part, served)
        return part

    monkeypatch.setattr(fetch_parts, "download", fake_download)
    log = _Log()
    served["avsr/model.py"] = b"print('changed')\n"
    with pytest.raises(bc.BundleError) as caught:
        fetch_parts.ensure_upstream(log)
    assert "avsr/model.py" in caught.value.message and not bc.UPSTREAM.exists(), "내용이 다른 코드는 두지 않는다"
    assert len(calls) == 2, "한 번은 새로 받아 본다"
    served.update(good, extra=b"x")
    with pytest.raises(bc.BundleError):
        fetch_parts.ensure_upstream(log)
    assert not bc.UPSTREAM.exists(), "목록에 없는 파일이 더 있어도 거부한다"
    del served["extra"]
    assert fetch_parts.ensure_upstream(log) == "fetched"
    assert (bc.UPSTREAM / "configs" / "v_inference.yaml").read_bytes() == b"a: 1\n"
    assert git_shim.read_head_commit(bc.UPSTREAM) == SHA, "인식 워커의 commit 확인이 통과해야 한다"
    count = len(calls)
    assert fetch_parts.ensure_upstream(log) == "present" and len(calls) == count, "있으면 다시 받지 않는다"
    (bc.UPSTREAM / ".git" / "HEAD").write_text("1" * 40 + "\n", encoding="utf-8")
    with pytest.raises(bc.BundleError) as caught:
        fetch_parts.ensure_upstream(log)
    assert "지운 뒤" in caught.value.hint, "다른 commit의 폴더를 마음대로 지우지 않는다"


def test_ensure_weights_checks_hash_and_follows_drive_form(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import hashlib  # noqa: PLC0415

    _point_root(monkeypatch, tmp_path)
    payload = b"weights" * 100
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(bc, "core_constants", lambda root=None: {"upstream_commit": SHA, "checkpoint_sha256": digest})
    form = ('<form id="download-form" action="https://drive.usercontent.google.com/download" method="get">'
            f'<input type="hidden" name="id" value="{fetch_parts.WEIGHTS_FILE_ID}">'
            '<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="abc-1"></form>')
    urls: list[str] = []
    body = {"data": b"broken"}

    def fake_download(url: str, part: Path, label: str, log: object, **kwargs: object) -> Path:
        urls.append(url)
        if len(urls) == 1:
            raise fetch_parts.HtmlReply(form)
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(body["data"])
        return part

    monkeypatch.setattr(fetch_parts, "download", fake_download)
    with pytest.raises(bc.BundleError) as caught:
        fetch_parts.ensure_weights(_Log())
    assert "SHA-256" in caught.value.message and not bc.WEIGHTS.exists()
    assert not (fetch_parts.downloads_dir() / "multiview_lip.pt.part").exists(), "틀린 파일은 지우고 새로 받게 한다"
    assert "uuid=abc-1" in urls[1] and urls[1].startswith("https://drive.usercontent.google.com/download?")
    urls.clear()
    body["data"] = payload
    assert fetch_parts.ensure_weights(_Log()) == "fetched" and bc.WEIGHTS.read_bytes() == payload
    assert fetch_parts.ensure_weights(_Log()) == "present"
    bc.WEIGHTS.unlink()

    def always_html(url: str, part: Path, label: str, log: object, **kwargs: object) -> Path:
        raise fetch_parts.HtmlReply("<html>Too many users have viewed or downloaded this file recently.</html>")

    monkeypatch.setattr(fetch_parts, "download", always_html)
    with pytest.raises(bc.BundleError) as caught:
        fetch_parts.ensure_weights(_Log())
    assert fetch_parts.WEIGHTS_PAGE in caught.value.hint, "한도 초과 화면이면 손으로 받는 방법을 알려 준다"
    assert fetch_parts.drive_form_url(form.replace("drive.usercontent.google.com", "evil.example.com")) is None
    assert fetch_parts.drive_form_url(form.replace(fetch_parts.WEIGHTS_FILE_ID, "other")) is None


def test_download_resumes_and_rejects_html(tmp_path: Path) -> None:
    import http.server  # noqa: PLC0415

    payload = bytes(range(256)) * 40
    seen: list[str | None] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/page":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<html>quota</html>")
                return
            asked = self.headers.get("Range")
            seen.append(asked)
            start = int(asked.split("=")[1].rstrip("-")) if asked else 0
            self.send_response(206 if asked else 200)
            if asked:
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload) - start))
            self.end_headers()
            self.wfile.write(payload[start:])

        def log_message(self, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        part = tmp_path / "dl" / "file.part"
        part.parent.mkdir()
        part.write_bytes(payload[:1000])
        assert fetch_parts.download(base + "/file", part, "시험", _Log(), expected_bytes=len(payload)) == part
        assert part.read_bytes() == payload and seen == ["bytes=1000-"], "받다 만 데부터 이어서 받는다"
        fetch_parts.download(base + "/file", part, "시험", _Log(), expected_bytes=len(payload))
        assert len(seen) == 1, "다 받은 파일은 다시 받지 않는다"
        with pytest.raises(fetch_parts.HtmlReply):
            fetch_parts.download(base + "/page", tmp_path / "dl" / "page.part", "시험", _Log(), reject_html=True)
        with pytest.raises(bc.BundleError) as caught:
            fetch_parts.download(base + "/file", tmp_path / "dl" / "short.part", "시험", _Log(),
                                 expected_bytes=len(payload) + 5, attempts=1)
        assert "크기" in caught.value.message
    finally:
        server.shutdown()
        server.server_close()


def _fake_prebuilt(root: Path, source_sha: str = "a" * 64) -> dict:
    import hashlib  # noqa: PLC0415

    builds = {}
    for key in fetch_parts.SCREEN_BUILDS:
        folder = root / "deploy" / "prebuilt" / key
        (folder / "assets").mkdir(parents=True)
        (folder / "index.html").write_bytes(f"<html>{key}</html>".encode())
        (folder / "assets" / "index.js").write_bytes(b"console.log(1)")
        builds[key] = {"files": {rel: bc.sha256_file(folder / rel) for rel in ("index.html", "assets/index.js")}}
    manifest = {"schema": fetch_parts.PREBUILT_SCHEMA, "source_sha256": source_sha, "builds": builds,
                "wasm": {"package": "@mediapipe/tasks-vision", "version": "0.0.1",
                         "url": "https://registry.npmjs.org/x.tgz", "integrity": "sha512-x",
                         "files": {"vision.wasm": hashlib.sha256(b"wasm").hexdigest()}}}
    bc.save_json(root / "deploy" / "prebuilt" / "manifest.json", manifest)
    public = root / "frontend" / "public" / "models"
    public.mkdir(parents=True, exist_ok=True)
    (public / "face.tflite").write_bytes(b"model")
    return manifest


def test_ensure_screens_composes_from_prebuilt_and_keeps_own_builds(monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path: Path) -> None:
    _point_root(monkeypatch, tmp_path)
    _fake_prebuilt(tmp_path)
    wasm = tmp_path / "wasm"
    wasm.mkdir()
    (wasm / "vision.wasm").write_bytes(b"wasm")
    fetched: list[int] = []
    monkeypatch.setattr(fetch_parts, "ensure_wasm", lambda manifest, log: fetched.append(1) or wasm)
    own = tmp_path / "frontend" / "dist-relay"
    own.mkdir(parents=True)
    (own / "index.html").write_text("<html>built by npm</html>", encoding="utf-8")
    result = fetch_parts.ensure_screens(_Log())
    assert result == {"screen": "composed", "screen-relay": "own"}, "직접 빌드한 화면은 건드리지 않는다"
    dist = tmp_path / "frontend" / "dist"
    assert (dist / "index.html").read_bytes() == b"<html>screen</html>"
    assert (dist / "assets" / "index.js").is_file() and (dist / "models" / "face.tflite").read_bytes() == b"model"
    assert (dist / "mediapipe" / "wasm" / "vision.wasm").read_bytes() == b"wasm"
    assert (own / "index.html").read_text(encoding="utf-8") == "<html>built by npm</html>"
    assert fetch_parts.ensure_screens(_Log())["screen"] == "present" and len(fetched) == 1, "같은 준비물이면 다시 만들지 않는다"
    import shutil  # noqa: PLC0415

    shutil.rmtree(tmp_path / "deploy" / "prebuilt")
    (tmp_path / "frontend" / "public" / "models" / "face.tflite").write_bytes(b"model")
    manifest = _fake_prebuilt(tmp_path, "b" * 64)
    assert manifest["source_sha256"] == "b" * 64
    assert fetch_parts.ensure_screens(_Log())["screen"] == "composed", "저장소를 새로 받아 준비물이 바뀌면 다시 만든다"
    (tmp_path / "deploy" / "prebuilt" / "screen" / "assets" / "index.js").write_bytes(b"tampered")
    bc.save_json(fetch_parts.screens_state_path(), {})
    shutil.rmtree(dist)
    with pytest.raises(bc.BundleError):
        fetch_parts.ensure_screens(_Log())
    assert not dist.exists() and not dist.with_name("dist.staging").exists(), "목록과 다른 준비물로는 만들지 않는다"


def test_ensure_wasm_checks_package_integrity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import base64  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    import io as _io  # noqa: PLC0415
    import tarfile  # noqa: PLC0415

    _point_root(monkeypatch, tmp_path)
    buffer = _io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for name, data in (("package/wasm/vision.wasm", b"wasm"), ("package/wasm/other.js", b"skip"),
                           ("package/../evil.wasm", b"bad"), ("package/vision_bundle.mjs", b"code")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, _io.BytesIO(data))
    blob = buffer.getvalue()
    manifest = {"wasm": {"package": "@mediapipe/tasks-vision", "version": "0.0.1", "url": "https://registry.npmjs.org/x.tgz",
                         "integrity": "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode(),
                         "files": {"vision.wasm": hashlib.sha256(b"wasm").hexdigest()}}}

    def fake_download(url: str, part: Path, label: str, log: object, **kwargs: object) -> Path:
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(blob)
        return part

    monkeypatch.setattr(fetch_parts, "download", fake_download)
    folder = fetch_parts.ensure_wasm(manifest, _Log())
    assert sorted(p.name for p in folder.iterdir()) == ["vision.wasm"], "목록에 있는 wasm 파일만 꺼낸다"
    assert not (tmp_path / "deploy" / "runtime" / "evil.wasm").exists()
    manifest["wasm"]["integrity"] = "sha512-" + base64.b64encode(b"0" * 64).decode()
    manifest["wasm"]["version"] = "0.0.2"
    with pytest.raises(bc.BundleError) as caught:
        fetch_parts.ensure_wasm(manifest, _Log())
    assert "지문" in caught.value.message


def test_ensure_parts_does_nothing_in_a_complete_bundle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _point_root(monkeypatch, tmp_path)
    monkeypatch.setattr(bc, "core_constants", lambda root=None: {"upstream_commit": SHA, "checkpoint_sha256": "0" * 64})
    (bc.UPSTREAM / "configs").mkdir(parents=True)
    (bc.UPSTREAM / "configs" / "v_inference.yaml").write_text("a: 1\n", encoding="utf-8")
    fetch_parts.write_minimal_git(bc.UPSTREAM, SHA)
    bc.WEIGHTS.parent.mkdir(parents=True)
    bc.WEIGHTS.write_bytes(b"w")
    for folder in ("dist", "dist-relay"):
        (tmp_path / "frontend" / folder).mkdir(parents=True)
        (tmp_path / "frontend" / folder / "index.html").write_text("<html></html>", encoding="utf-8")
    bc.FILTER_SERVER_SCRIPT.parent.mkdir(parents=True)
    bc.FILTER_SERVER_SCRIPT.write_text("", encoding="utf-8")

    def no_network(*args: object, **kwargs: object) -> Path:
        raise AssertionError("묶음에서는 아무것도 받지 않는다")

    monkeypatch.setattr(fetch_parts, "download", no_network)
    result = fetch_parts.ensure_parts(_Log(), skip_tunnel=True)
    assert result == {"upstream": "present", "weights": "present", "screens": {"screen": "own", "screen-relay": "own"},
                      "thresholds": "none", "cloudflared": "skipped", "fetched": False}
    bc.CLOUDFLARED.write_bytes(b"exe")
    assert fetch_parts.ensure_parts(_Log())["cloudflared"] == "present"


def test_cloudflared_failure_does_not_stop_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _point_root(monkeypatch, tmp_path)
    bc.FILTER_SERVER_SCRIPT.parent.mkdir(parents=True)
    bc.FILTER_SERVER_SCRIPT.write_text("", encoding="utf-8")

    def wrong_file(url: str, part: Path, label: str, log: object, **kwargs: object) -> Path:
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"not cloudflared")
        return part

    monkeypatch.setattr(fetch_parts, "download", wrong_file)
    log = _Log()
    assert fetch_parts.ensure_cloudflared(log) == "failed" and not bc.CLOUDFLARED.exists()
    assert any("시연_실행_터널.bat" in line for line in log.lines)
    assert fetch_parts.CLOUDFLARED_SHA256 in build_bundle.CLOUDFLARED_KNOWN_SHA256
    assert build_bundle.CLOUDFLARED_KNOWN_SHA256[fetch_parts.CLOUDFLARED_SHA256] == fetch_parts.CLOUDFLARED_VERSION
    assert fetch_parts.CLOUDFLARED_VERSION in fetch_parts.CLOUDFLARED_URL


def test_thresholds_copied_from_prebuilt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = (fetch_parts.prebuilt_dir() / "ward_thresholds.json").read_bytes()
    _point_root(monkeypatch, tmp_path)
    assert fetch_parts.ensure_thresholds(_Log()) == "none"
    (tmp_path / "deploy" / "prebuilt").mkdir()
    (tmp_path / "deploy" / "prebuilt" / "ward_thresholds.json").write_bytes(source)
    assert fetch_parts.ensure_thresholds(_Log()) == "copied"
    assert bc.load_ward_thresholds()["values"]["enroll_max_distance"] == 0.26
    assert fetch_parts.ensure_thresholds(_Log()) == "present"


def test_root_launchers_are_the_templates_with_crlf() -> None:
    for name in build_bundle.ROOT_SCRIPTS:
        template = (DEPLOY / "templates" / name).read_bytes()
        assert (bc.ROOT / name).read_bytes() == template, f"{name}: 저장소 맨 위 파일은 templates와 같아야 한다"
        assert b"\r\n" in template and b"\n" not in template.replace(b"\r\n", b""), f"{name}: CRLF 줄바꿈"
    setup = (DEPLOY / "templates" / "설치.bat").read_text(encoding="utf-8")
    assert bc.PYTHON_DOWNLOAD_URL in setup, "설치.bat이 받는 파이썬과 안내하는 파이썬이 같아야 한다"
    assert "5EE42C4EEE1E6B4464BB23722F90B45303F79442DF63083F05322F1785F5FDDE" in setup, "받은 설치 파일의 지문을 확인한다"
    assert "InstallAllUsers=0" in setup and "choice /c YN" in setup, "묻고 나서, 이 사용자 계정에만 설치한다"
    assert "fetch_parts.py" in build_bundle.DEPLOY_FILES, "install.py가 불러오므로 묶음에도 들어가야 한다"


def test_vc_redist_offer_needs_consent_and_microsoft_signature(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _point_root(monkeypatch, tmp_path)
    monkeypatch.setattr(fetch_parts, "ask_yes", lambda question, assume_yes=False: False)

    def no_download(*args: object, **kwargs: object) -> Path:
        raise AssertionError("동의 없이 받지 않는다")

    monkeypatch.setattr(fetch_parts, "download", no_download)
    assert fetch_parts.offer_vc_redist(_Log()) is False

    def fake_download(url: str, part: Path, label: str, log: object, **kwargs: object) -> Path:
        assert url == bc.VC_REDIST_URL
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"MZ")
        return part

    ran: list[list[str]] = []
    monkeypatch.setattr(fetch_parts, "ask_yes", lambda question, assume_yes=False: True)
    monkeypatch.setattr(fetch_parts, "download", fake_download)
    monkeypatch.setattr(fetch_parts, "signed_by", lambda path, signer: False)
    monkeypatch.setattr(fetch_parts.subprocess, "run", lambda cmd, **kwargs: ran.append(cmd))
    assert fetch_parts.offer_vc_redist(_Log()) is False and not ran, "서명을 확인하지 못한 파일은 실행하지 않는다"
    assert install.check_python.__defaults__ == (False,)


def test_download_falls_back_to_windows_curl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """파이썬 연결이 막힌 노트북(새 Windows의 인증서 문제 등)에서는 Windows에 들어 있는 curl로 받는다."""
    import http.server  # noqa: PLC0415
    import ssl  # noqa: PLC0415

    if not fetch_parts.curl_path():
        pytest.skip("curl.exe가 없는 PC")
    payload = bytes(range(256)) * 20

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            page = self.path == "/page"
            body = b"<html>quota</html>" if page else payload
            asked = self.headers.get("Range")
            start = int(asked.split("=")[1].rstrip("-")) if asked and not page else 0
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Type", "text/html; charset=utf-8" if page else "application/octet-stream")
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])

        def log_message(self, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opened: list[str] = []

    def no_certificate(url: str, offset: int, timeout: float) -> object:
        opened.append(url)
        raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] unable to get "
                                                                    "local issuer certificate"))

    monkeypatch.setattr(fetch_parts, "_open", no_certificate)
    monkeypatch.setattr(fetch_parts.time, "sleep", lambda seconds: None)
    try:
        log = _Log()
        part = tmp_path / "dl" / "file.part"
        assert fetch_parts.download(base + "/file", part, "시험", log, expected_bytes=len(payload)) == part
        assert part.read_bytes() == payload
        assert len(opened) == 1, "인증서 문제는 다시 해도 같으므로 바로 curl로 넘어간다"
        assert any("curl" in line for line in log.lines)
        half = tmp_path / "dl" / "half.part"
        half.write_bytes(payload[:700])
        fetch_parts.download(base + "/file", half, "시험", _Log(), expected_bytes=len(payload))
        assert half.read_bytes() == payload, "curl도 받다 만 데부터 이어서 받는다"
        with pytest.raises(fetch_parts.HtmlReply) as page:
            fetch_parts.download(base + "/page", tmp_path / "dl" / "page.part", "시험", _Log(), reject_html=True)
        assert "quota" in page.value.body and not (tmp_path / "dl" / "page.part").exists()
        server.shutdown()
        server.server_close()
        with pytest.raises(bc.BundleError) as caught:
            fetch_parts.download(base + "/file", tmp_path / "dl" / "gone.part", "시험", _Log(), attempts=1)
        assert "인증서" in caught.value.message and "curl로도 받지 못했습니다" in caught.value.message
        assert "테더링" in caught.value.hint
    finally:
        server.shutdown()
        server.server_close()


def test_download_python_errors_and_disk_full(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ssl  # noqa: PLC0415

    assert fetch_parts.is_certificate_problem(urllib.error.URLError(ssl.SSLCertVerificationError(1, "x")))
    assert fetch_parts.is_certificate_problem(OSError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"))
    assert not fetch_parts.is_certificate_problem(urllib.error.URLError(TimeoutError("timed out")))
    used: list[str] = []
    monkeypatch.setattr(fetch_parts, "curl_download", lambda *args, **kwargs: used.append("curl"))

    def full(url: str, offset: int, timeout: float) -> object:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(fetch_parts, "_open", full)
    with pytest.raises(fetch_parts.DiskFull):
        fetch_parts.download("http://127.0.0.1:9/x", tmp_path / "x.part", "시험", _Log())
    assert not used, "디스크가 찼을 때는 다른 방법으로 다시 받지 않는다"
    monkeypatch.setattr(fetch_parts, "curl_path", lambda: None)
    monkeypatch.setattr(fetch_parts, "_open", lambda url, offset, timeout: (_ for _ in ()).throw(TimeoutError("timed out")))
    monkeypatch.setattr(fetch_parts.time, "sleep", lambda seconds: None)
    log = _Log()
    with pytest.raises(bc.BundleError) as caught:
        fetch_parts.download("http://127.0.0.1:9/x", tmp_path / "y.part", "시험", log, attempts=3)
    assert "TimeoutError" in caught.value.message and sum("끊겼습니다" in line for line in log.lines) == 2
    assert "fetch_parts.reachable(url)" in (DEPLOY / "install.py").read_text(encoding="utf-8")

