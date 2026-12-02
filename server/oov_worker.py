"""원본 워커(backend/services/olkavs_worker.py)에 '목록 밖 말 거르기 점수'만 덧붙인 워커.

원본 파일은 고치지 않는다. 원본 워커 모듈을 그대로 불러오고, 공용 코어의 recognize() 결과에 칸 하나를 더한다.

더하는 것 (병실 묶음 = decoder 'ctc' 이고 지정 문장 결과가 있을 때만):
    result["phrase"]["oov"] = {
        "version": "ward-oov-1",
        "frames": T,                              # 로그확률 프레임 수
        "free_total": 자유 디코딩 글자열의 CTC 로그우도 (글자가 없으면 '전부 빈칸' 경로),
        "lr_frame": {1등 ID: 값, 2등 ID: 값},      # (명령 로그우도 − free_total) ÷ T
        "rule": {"min_lr_frame": …, "enroll_alarm_distance": …},
    }

그 밖의 값(글자, 점수, 차이, confidence, raw_score, 은닉 특징)은 원본과 같다. 이 칸을 만들다 실패하면 칸 없이
원본 결과를 그대로 돌려준다(화면은 칸이 없으면 지금처럼 판정한다).

기준값은 P01·P03 조정 자료로 정해 P02에 한 번 적용해 본 값이다(oov_filter/결과_목록밖거르기_2026-12-01.md).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True  # 원본 폴더에 __pycache__를 만들지 않는다

OOV_VERSION: str = "ward-oov-1"
BLANK: int = 3
DEFAULT_MIN_LR_FRAME: float = -0.6272
"""글자 긴급 후보가 '강한 긴급 가능성'이 되는 프레임당 점수 차이 하한."""
DEFAULT_ENROLL_ALARM_DISTANCE: float = 0.34
"""등록 1등이 긴급 명령일 때 '강한 긴급 가능성'으로 남기는 등록 거리 상한."""


def origin_root() -> Path:
    """원본 프로젝트 폴더 (환경 변수 WARD_OVERLAY_ORIGIN, 서버가 넣어 준다)."""
    value = os.environ.get("WARD_OVERLAY_ORIGIN")
    if not value:
        raise RuntimeError("WARD_OVERLAY_ORIGIN 환경 변수가 없습니다 (server.py로 실행하세요)")
    return Path(value)


def _env_float(name: str, default: float) -> float:
    """환경 변수의 유한한 실수. 없거나 형식이 틀리면 기본값."""
    try:
        value = float(os.environ[name])
        return value if math.isfinite(value) else default
    except (KeyError, ValueError):
        return default


def oov_rule() -> dict[str, float]:
    """화면에 함께 보내는 기준값."""
    return {"min_lr_frame": _env_float("WARD_OOV_MIN_LR_FRAME", DEFAULT_MIN_LR_FRAME),
            "enroll_alarm_distance": _env_float("WARD_OOV_ENROLL_ALARM_DISTANCE", DEFAULT_ENROLL_ALARM_DISTANCE)}


def oov_info(core: Any, log_probs: Any, bundle: Any, phrases: list[dict[str, Any]], result: dict[str, Any]
             ) -> dict[str, Any] | None:
    """지정 문장 결과의 1·2등 명령에 대해 프레임당 점수 차이를 계산한다.

    Args:
        core: 원본 공용 코어 모듈(olkavs_transcribe).
        log_probs: recognize()가 지정 문장 점수에 쓴 로그확률 (T×V, FP64 CPU).
        bundle: 모델 묶음(사전 포함).
        phrases: 후보 [{id, text}].
        result: recognize() 결과 (raw_score, phrase).

    Returns:
        phrase.oov에 넣을 값. 계산할 수 없으면 None.
    """
    try:
        phrase = result.get("phrase")
        if not isinstance(phrase, dict):
            return None
        frames = int(log_probs.shape[0])
        if frames <= 0:
            return None
        raw = result.get("raw_score")
        free_total = float(raw) if raw is not None else float(log_probs[:, BLANK].sum())
        texts = {str(p["id"]): str(p["text"]) for p in phrases}
        lr_frame: dict[str, float] = {}
        for cid in (phrase.get("id"), phrase.get("runner_up_id")):
            if not isinstance(cid, str) or cid not in texts or cid in lr_frame:
                continue
            score = core.ctc_forced_score(log_probs, core.phrase_tokens(texts[cid], bundle), blank=BLANK)
            if score.get("status") != "ok":
                continue
            value = (float(score["total"]) - free_total) / frames
            if math.isfinite(value):
                lr_frame[cid] = value
        if not math.isfinite(free_total) or not lr_frame:
            return None
        return {"version": OOV_VERSION, "frames": frames, "free_total": free_total, "lr_frame": lr_frame,
                "rule": oov_rule()}
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"[oov] 거르기 점수 계산 실패: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return None


def patch_core(core: Any) -> Any:
    """공용 코어의 recognize()를 감싸 병실 묶음 결과에 phrase.oov를 더한다 (그 밖의 동작은 그대로)."""
    original_recognize = core.recognize

    def recognize(frames: Any, device: str, decoder: str = "hybrid", phrases: Any = None, hidden_out: Any = None
                  ) -> dict[str, Any]:
        """원본 recognize()와 같은 결과 + (병실 묶음이면) phrase.oov."""
        if decoder != "ctc" or not phrases:
            return original_recognize(frames, device, decoder, phrases, hidden_out=hidden_out)
        captured: dict[str, Any] = {}
        original_score = core.score_phrases

        def capture(log_probs: Any, phrase_list: Any, bundle: Any) -> Any:
            captured.update(log_probs=log_probs, bundle=bundle)
            return original_score(log_probs, phrase_list, bundle)

        core.score_phrases = capture
        try:
            result = original_recognize(frames, device, decoder, phrases, hidden_out=hidden_out)
        finally:
            core.score_phrases = original_score
        try:
            if captured and isinstance(result.get("phrase"), dict):
                info = oov_info(core, captured["log_probs"], captured["bundle"], list(phrases), result)
                if info is not None:
                    result["phrase"]["oov"] = info
        except Exception as exc:  # noqa: BLE001 - 덧붙이는 칸 때문에 인식이 실패하면 안 된다
            print(f"[oov] 결과에 붙이지 못함: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return result

    core.recognize = recognize
    return core


def main() -> int:
    """원본 워커를 불러와 코어만 감싼 뒤 그대로 실행한다."""
    try:
        sys.path.insert(0, str(origin_root() / "backend" / "services"))
        import olkavs_worker as base  # noqa: PLC0415 - 원본 워커
    except (ImportError, RuntimeError) as exc:
        print(f"[oov] 원본 워커를 불러오지 못했습니다: {exc}", file=sys.stderr, flush=True)
        return 1
    load_core = base._load_core  # noqa: SLF001 - 원본의 코어 불러오기를 감싼다

    def load_patched() -> Any:
        return patch_core(load_core())

    base._load_core = load_patched  # noqa: SLF001
    return base.main()


if __name__ == "__main__":
    sys.exit(main())
