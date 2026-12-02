// UploadPage.jsx — SCR-01 영상 업로드 화면.
// 상태 흐름(8.1.3): IDLE → FILE_SELECTED → UPLOADING → INFERRING → DONE/TIMEOUT/ERROR
// Tailwind CSS만 사용. 틀과 색은 병실 화면과 같다 (ToolShell, toolStyles).

import React, { useCallback, useState } from 'react';

import { startInfer, uploadRecording, uploadVideo } from '../api/client';
import { START_ERROR, errorMessageFrom } from '../api/pollOutcome';
import DropZone from '../components/DropZone';
import ErrorModal from '../components/ErrorModal';
import ProgressBar from '../components/ProgressBar';
import ResultPoller from '../components/ResultPoller';
import ToolShell from '../components/ToolShell';
import { BTN_PRIMARY, BTN_SECONDARY, CARD, NOTE_WARN, PAGE_LEAD, PAGE_TITLE } from '../components/toolStyles';
import { isWebmFileName } from '../record/recordFlow';

/** 글 속 링크처럼 보이는 버튼. */
const LINK = 'font-bold text-ward-blue underline underline-offset-[3px] hover:text-ward-blueDark disabled:cursor-not-allowed disabled:opacity-45';

/**
 * 업로드 페이지 (SCR-01).
 *
 * @param {object} props
 * @param {(payload: {sessionId: string, fileName: string, results: Array, warnings: string[],
 *   model: object|null, origin: 'upload'}) => void} [props.onComplete]
 *   추론 완료 시 결과 화면으로 전환하기 위한 콜백 (App 라우팅에서 연결).
 * @param {() => void} [props.onWebcam] 웹캠 실시간 모드로 전환.
 * @param {() => void} [props.onCapture] 파일럿 촬영 화면으로 전환.
 * @param {() => void} [props.onRecord] 녹화→분석 화면으로 전환 (6단계).
 * @param {() => void} [props.onHome] 첫 화면으로 돌아가기.
 * @returns {JSX.Element}
 */
export default function UploadPage({ onComplete, onWebcam, onCapture, onRecord, onHome }) {
  const [phase, setPhase] = useState('IDLE');
  const [file, setFile] = useState(null);
  const [agreed, setAgreed] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [inferPct, setInferPct] = useState(0);
  const [sessionId, setSessionId] = useState(null);
  const [modal, setModal] = useState(null); // { type, message }

  const busy = phase === 'UPLOADING' || phase === 'INFERRING';
  const showProgress = ['UPLOADING', 'INFERRING', 'DONE', 'TIMEOUT', 'ERROR'].includes(phase);

  const handleFileSelect = (f) => {
    setFile(f);
    setPhase(f ? 'FILE_SELECTED' : 'IDLE');
  };

  const handleStart = async () => {
    if (!file || !agreed || busy) return;
    setPhase('UPLOADING');
    setUploadPct(0);
    try {
      // WebM(촬영·녹화 화면에서 저장한 파일)은 녹화 경로로 보낸다. 이 경로는 업로드와 동시에 Job을 만든다.
      const webm = isWebmFileName(file.name);
      const up = webm ? await uploadRecording(file, 'video/webm', setUploadPct) : await uploadVideo(file, setUploadPct);
      if (!up?.session_id) throw new Error('missing session_id');
      // 그 밖의 형식은 POST /api/infer가 Job을 만든다. 응답을 받은 뒤에 폴러를 마운트해야 첫 폴링이 404가 되지 않는다.
      if (!webm) await startInfer(up.session_id);
      setSessionId(up.session_id);
      setInferPct(0);
      setPhase('INFERRING');
    } catch (err) {
      setModal({ type: 'UPLOAD_ERROR', message: errorMessageFrom(err, START_ERROR) });
      setPhase('ERROR');
    }
  };

  const handleRetry = () => {
    setModal(null);
    setUploadPct(0);
    setInferPct(0);
    setSessionId(null);
    setPhase(file ? 'FILE_SELECTED' : 'IDLE');
  };

  // 폴러 콜백
  const onProgress = useCallback((p) => setInferPct(p), []);
  const onDone = useCallback(
    (results, warnings, model) => {
      setInferPct(100);
      setPhase('DONE');
      if (typeof onComplete === 'function') {
        onComplete({
          sessionId, fileName: file?.name, results, warnings: warnings || [], model: model || null, origin: 'upload',
        });
      }
    },
    [onComplete, sessionId, file],
  );
  const onTimeout = useCallback(() => setPhase('TIMEOUT'), []);
  const onError = useCallback((message, err) => {
    setModal({ type: 'UPLOAD_ERROR', message: err ? errorMessageFrom(err, message) : message });
    setPhase('ERROR');
  }, []);

  return (
    <ToolShell
      current="영상 파일 분석"
      onHome={onHome}
      homeDisabled={busy}
      actions={onRecord && (
        <button type="button" onClick={onRecord} disabled={busy} aria-label="녹화해서 분석 화면으로 전환">
          녹화해서 분석 →
        </button>
      )}
    >
      <header className="mb-5">
        <h1 className={PAGE_TITLE}>영상 파일 분석</h1>
        <p className={PAGE_LEAD}>저장된 영상을 올리면 입 모양을 읽어 글로 바꿉니다.</p>
      </header>

      <section className={CARD} aria-label="영상 올리기">
        {/* 드롭존 */}
        <DropZone file={file} onFileSelect={handleFileSelect} disabled={busy} />

        {/* 개인정보 안내 (항상 표시) */}
        <p className="mt-3 text-[13px] text-ward-muted">업로드된 영상은 분석 완료 후 즉시 삭제됩니다.</p>

        {/* 진행 상태 */}
        {showProgress && (
          <div className="mt-5">
            <ProgressBar
              status={phase}
              progress={phase === 'UPLOADING' ? uploadPct : inferPct}
            />
          </div>
        )}

        {/* 타임아웃/에러 재시도 안내 */}
        {(phase === 'TIMEOUT' || phase === 'ERROR') && (
          <div className={`mt-4 flex flex-wrap items-center justify-between gap-3 ${NOTE_WARN}`}>
            <span>
              {phase === 'TIMEOUT'
                ? '응답이 지연되고 있습니다. 다시 시도해 주세요.'
                : '문제가 발생했습니다. 다시 시도해 주세요.'}
            </span>
            <button type="button" onClick={handleRetry} aria-label="다시 시도" className={BTN_SECONDARY}>
              재시도
            </button>
          </div>
        )}

        {/* 동의 체크박스 */}
        <label className="mt-5 flex cursor-pointer items-start gap-3 rounded-[12px] border border-ward-line px-4 py-3 text-[15px] text-ward-ink">
          <input
            type="checkbox"
            checked={agreed}
            onChange={(e) => setAgreed(e.target.checked)}
            disabled={busy}
            className="mt-0.5 h-5 w-5 shrink-0 accent-[#1e40af]"
          />
          <span>시연 영상은 사전 동의된 데이터 또는 공개 데이터입니다.</span>
        </label>

        {/* 분석 시작 */}
        <button
          type="button"
          onClick={handleStart}
          disabled={!file || !agreed || busy}
          aria-label="분석 시작"
          className={`mt-4 w-full ${BTN_PRIMARY}`}
        >
          {busy ? '처리 중...' : '분석 시작'}
        </button>
        {!busy && (!file || !agreed) && (
          <p className="mt-2 text-center text-[13px] text-ward-muted">
            {!file ? '영상을 고르면 시작할 수 있어요.' : '위 확인 칸에 표시하면 시작할 수 있어요.'}
          </p>
        )}
      </section>

      {(onCapture || onWebcam) && (
        <p className="mt-5 px-1 text-[14px] text-ward-muted">
          그 밖의 도구:{' '}
          {onCapture && (
            <button type="button" onClick={onCapture} disabled={busy} aria-label="파일럿 촬영 화면으로 전환" className={LINK}>
              파일럿 촬영
            </button>
          )}
          {onCapture && onWebcam && ' · '}
          {onWebcam && (
            <button type="button" onClick={onWebcam} disabled={busy} aria-label="웹캠 모드로 전환" className={LINK}>
              웹캠 실시간(실험)
            </button>
          )}
        </p>
      )}

      {/* 추론 폴러 (INFERRING 동안만 마운트) */}
      {phase === 'INFERRING' && sessionId && (
        <ResultPoller
          sessionId={sessionId}
          onProgress={onProgress}
          onDone={onDone}
          onTimeout={onTimeout}
          onError={onError}
        />
      )}

      {/* 에러 모달 */}
      {modal && (
        <ErrorModal
          type={modal.type}
          message={modal.message}
          onRetry={handleRetry}
          onClose={() => setModal(null)}
        />
      )}
    </ToolShell>
  );
}
