"""깃허브에서 받아 바로 설치할 수 있게, 저장소에 넣어 둘 준비물을 만든다 (개발 PC에서 실행).

사용법 (저장소 최상위에서, 화면 코드를 고쳐 커밋한 뒤):
  py -3.11 deploy/build_prebuilt.py [--freeze docs/병실명령_동결_2026-11-10.json] [--allow-dirty]

만드는 것 (모두 커밋한다):
  deploy/prebuilt/screen/        npm run build 결과에서 index.html과 assets만
  deploy/prebuilt/screen-relay/  npm run build:relay 결과에서 index.html과 assets만 (다른 기기용 화면)
  deploy/prebuilt/manifest.json  화면 원본 지문, 파일별 SHA-256, MediaPipe wasm 꾸러미의 주소·지문
  deploy/prebuilt/ward_thresholds.json  커밋한 동결 파일에서 꺼낸 병실 기준값 4개
  deploy/upstream_tree.json      공식 모델 코드 고정 commit의 파일 목록과 git 지문

빌드 결과에서 frontend/public 파일(얼굴 검출 모델)과 MediaPipe wasm(33MB)은 뺀다. 설치할 때 public은 저장소에서,
wasm은 npm 등록소에서 받아 합친다(deploy/fetch_parts.py). 화면 원본을 고치고 이 스크립트를 다시 돌리지 않으면
deploy/tests의 시험이 실패한다.

필요한 것: Node(npm)와 frontend/node_modules, git, experiments/olkavs_official/upstream(.git 포함).
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_common as bc  # noqa: E402
import fetch_parts as fp  # noqa: E402

REPO: Path = bc.ROOT
FRONTEND: Path = REPO / "frontend"
DEFAULT_FREEZE = "docs/병실명령_동결_2026-11-10.json"
WASM_PACKAGE = "@mediapipe/tasks-vision"


def log(text: str) -> None:
    """한 줄 출력."""
    print(text, flush=True)


def git(*args: str, cwd: Path = REPO) -> str:
    """git 명령 출력.

    Raises:
        BundleError: git이 실패했을 때.
    """
    try:
        return subprocess.run(["git", "-C", str(cwd), "-c", "core.quotepath=off", *args], check=True,
                              capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise bc.BundleError(f"git {' '.join(args)} 실패: {getattr(exc, 'stderr', exc)}") from exc


def run_build(script: str) -> None:
    """frontend에서 npm run <script>.

    Raises:
        BundleError: npm이 없거나 빌드가 실패했을 때.
    """
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        raise bc.BundleError("npm을 찾지 못했습니다(이 PC에 Node가 필요합니다).")
    if not (FRONTEND / "node_modules" / ".bin").is_dir():
        raise bc.BundleError("frontend/node_modules가 없습니다.", "frontend 폴더에서 npm.cmd install을 먼저 하세요.")
    try:
        result = subprocess.run([npm, "run", script], cwd=str(FRONTEND), capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
    except OSError as exc:
        raise bc.BundleError(f"npm run {script} 실행 실패: {exc}") from exc
    if result.returncode != 0:
        raise bc.BundleError(f"화면 빌드(npm run {script})에 실패했습니다.", (result.stdout + result.stderr)[-1500:])


def public_files() -> set[str]:
    """frontend/public 안 파일의 상대 경로(빌드가 그대로 복사하는 파일)."""
    public = FRONTEND / "public"
    return {p.relative_to(public).as_posix() for p in public.rglob("*") if p.is_file()} if public.is_dir() else set()


def collect_build(key: str, skip: set[str]) -> dict[str, Any]:
    """빌드 폴더에서 준비물로 넣을 파일을 deploy/prebuilt/<key>로 복사하고 {files, wasm}을 돌려준다.

    Raises:
        BundleError: 빌드 결과가 없을 때.
    """
    dist = FRONTEND / fp.SCREEN_BUILDS[key]
    if not (dist / "index.html").is_file():
        raise bc.BundleError(f"빌드 결과가 없습니다: {dist}")
    target = fp.prebuilt_dir() / key
    if target.exists():
        shutil.rmtree(target)
    files: dict[str, str] = {}
    wasm: dict[str, str] = {}
    try:
        for path in sorted(p for p in dist.rglob("*") if p.is_file()):
            rel = path.relative_to(dist).as_posix()
            if rel.startswith("mediapipe/wasm/"):
                wasm[rel[len("mediapipe/wasm/"):]] = bc.sha256_file(path)
                continue
            if rel in skip:
                continue
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
            files[rel] = bc.sha256_file(out)
    except OSError as exc:
        raise bc.BundleError(f"준비물을 복사하지 못했습니다: {exc}") from exc
    if "index.html" not in files or not wasm:
        raise bc.BundleError(f"빌드 결과가 예상과 다릅니다(index.html 또는 mediapipe/wasm 없음): {dist}")
    return {"files": files, "wasm": wasm}


def wasm_package() -> dict[str, str]:
    """package-lock.json에서 MediaPipe 꾸러미의 판·주소·지문을 읽는다.

    Raises:
        BundleError: 값을 찾지 못했을 때.
    """
    try:
        lock = json.loads((FRONTEND / "package-lock.json").read_text(encoding="utf-8"))
        entry = lock["packages"]["node_modules/" + WASM_PACKAGE]
        info = {"package": WASM_PACKAGE, "version": str(entry["version"]), "url": str(entry["resolved"]),
                "integrity": str(entry["integrity"])}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise bc.BundleError(f"package-lock.json에서 {WASM_PACKAGE} 정보를 읽지 못했습니다: {exc}") from exc
    if not info["url"].startswith("https://registry.npmjs.org/") or not info["integrity"].startswith("sha512-"):
        raise bc.BundleError(f"{WASM_PACKAGE}의 주소나 지문 형식이 예상과 다릅니다: {info}")
    return info


def write_upstream_tree() -> dict[str, Any]:
    """공식 모델 코드의 고정 commit 파일 목록(git 지문)을 deploy/upstream_tree.json에 쓴다.

    Raises:
        BundleError: 작업 폴더의 upstream이 고정 commit이 아닐 때.
    """
    expected = bc.core_constants()["upstream_commit"]
    head = git("rev-parse", "HEAD", cwd=bc.UPSTREAM).strip()
    if head != expected:
        raise bc.BundleError(f"upstream의 commit이 고정 값과 다릅니다: {head}")
    files: dict[str, str] = {}
    for line in git("ls-tree", "-r", expected, cwd=bc.UPSTREAM).splitlines():
        meta, _, name = line.partition("\t")
        mode, kind, sha = meta.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise bc.BundleError(f"upstream에 보통 파일이 아닌 항목이 있습니다: {line}")
        files[name] = sha
    try:
        raw = subprocess.run(["git", "-C", str(bc.UPSTREAM), "cat-file", "commit", expected], check=True,
                             capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise bc.BundleError(f"upstream의 commit 원문을 읽지 못했습니다: {exc}") from exc
    doc = {"schema": fp.UPSTREAM_TREE_SCHEMA, "repo": fp.UPSTREAM_REPO, "commit": expected,
           "commit_object": base64.b64encode(raw).decode("ascii"), "files": files}
    bc.save_json(fp.upstream_tree_path(), doc)
    if fp.load_commit_object(expected) != raw:
        raise bc.BundleError("commit 원문의 지문이 commit 값과 맞지 않습니다.")
    return doc


def main(argv: list[str] | None = None) -> int:
    """명령줄 진입점."""
    bc.setup_console()
    parser = argparse.ArgumentParser(description="깃허브에서 받아 바로 설치할 수 있게 저장소에 넣을 준비물 만들기")
    parser.add_argument("--freeze", default=DEFAULT_FREEZE, help="커밋한 병실 동결 파일 (그 기준값 4개를 준비물에 넣는다)")
    parser.add_argument("--allow-dirty", action="store_true", help="frontend에 커밋하지 않은 수정이 있어도 만든다")
    args = parser.parse_args(argv)
    try:
        started = time.perf_counter()
        dirty = git("status", "--porcelain", "--", "frontend").strip()
        if dirty and not args.allow_dirty:
            raise bc.BundleError("frontend에 커밋하지 않은 수정이 있습니다.", dirty[:600] + "\n커밋한 뒤 다시 실행하세요.")
        commit = git("rev-parse", "HEAD").strip()
        source = fp.screen_source_sha256()
        log(f"화면 원본 지문 {source[:16]}..., 코드 commit {commit[:12]}")

        builds: dict[str, Any] = {}
        wasm_files: dict[str, str] | None = None
        skip = public_files()
        for key, script in (("screen", "build"), ("screen-relay", "build:relay")):
            log(f"npm run {script} ...")
            run_build(script)
            collected = collect_build(key, skip)
            if wasm_files is not None and collected["wasm"] != wasm_files:
                raise bc.BundleError("두 빌드의 MediaPipe wasm 파일이 서로 다릅니다.")
            wasm_files = collected["wasm"]
            size = sum((fp.prebuilt_dir() / key / rel).stat().st_size for rel in collected["files"])
            builds[key] = {"files": collected["files"], "bytes": size}
            log(f"  deploy/prebuilt/{key}: {len(collected['files'])}개 파일, {size / 1e3:.0f}KB")
        if fp.screen_source_sha256() != source:
            raise bc.BundleError("빌드하는 동안 화면 원본이 바뀌었습니다.", "다시 실행하세요.")

        manifest = {"schema": fp.PREBUILT_SCHEMA, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "source_commit": commit, "source_dirty": bool(dirty), "source_sha256": source, "builds": builds,
                    "wasm": {**wasm_package(), "files": wasm_files}}
        bc.save_json(fp.prebuilt_dir() / "manifest.json", manifest)

        import build_bundle  # noqa: PLC0415  (동결 파일 검사에 numpy가 든 개발 환경이 필요하다)

        thresholds = build_bundle.freeze_thresholds(args.freeze, commit)
        bc.save_json(fp.prebuilt_dir() / "ward_thresholds.json", thresholds)
        log(f"  병실 기준값: {bc.describe_thresholds(thresholds['values'])}")

        tree = write_upstream_tree()
        log(f"  공식 모델 코드 파일 목록: {len(tree['files'])}개 (commit {tree['commit'][:12]})")
        log(f"완료 ({time.perf_counter() - started:.0f}초). deploy/prebuilt 와 deploy/upstream_tree.json 을 커밋하세요.")
        return 0
    except bc.BundleError as exc:
        log(f"\n실패: {exc.message}")
        if exc.hint:
            log(exc.hint)
        return 1


if __name__ == "__main__":
    sys.exit(main())
