// ResultPage.jsx — SCR-02 추론 결과 화면.
// Tailwind CSS만 사용. 틀과 색은 병실 화면과 같다 (ToolShell, toolStyles).

import React, { useMemo, useState } from 'react';

import ResultList, { msToClock } from '../components/ResultList';
import ToolShell from '../components/ToolShell';
import { BTN_PRIMARY, BTN_SECONDARY, CARD, NOTE, NOTE_WARN, PAGE_TITLE } from '../components/toolStyles';
import { UNSEEN_PERSON_NOTICE, isNonRecognition, modelInfoLine, phraseCopySuffix } from '../results/markers';

/**
 * 결과 페이지 (SCR-02).
 *
 * @param {object} props
 * @param {string} [props.fileName] - 분석한 파일명.
 * @param {Array<{start_ms:number,end_ms:number,text:string,confidence:number|null}>} [props.results]
 * @param {string[]} [props.warnings] - 서버가 보낸 결과 품질 경고(낮은 프레임률 등).
 * @param {object|null} [props.model] - 결과를 만든 모델 정보 (GET /api/result 의 model). 없으면 표시하지 않는다.
 * @param {'upload'|'record'} [props.origin] - 'record'이면 돌아가기 버튼이 '다시 녹화'가 된다.
 * @param {() => void} [props.onNewFile] - '새 파일'/'다시 녹화' 클릭 시 이전 입력 화면으로 이동.
 * @param {() => void} [props.onHome] - 첫 화면으로 이동.
 * @returns {JSX.Element}
 */
export default function ResultPage({ fileName, results, warnings, model, origin, onNewFile, onHome }) {
  const items = useMemo(() => results || [], [results]);
  const notices = useMemo(
    () => (Array.isArray(warnings) ? warnings.filter((w) => typeof w === 'string' && w.trim()) : []),
    [warnings],
  );
  const [toast, setToast] = useState(null);
  const modelLine = useMemo(() => modelInfoLine(model), [model]);
  const backLabel = origin === 'record' ? '다시 녹화' : '새 파일';

  // 요약 집계
  const summary = useMemo(() => {
    const recognized = items.filter((i) => !isNonRecognition(i.text));
    const totalChars = recognized.reduce((acc, i) => acc + (i.text?.length || 0), 0);
    const confs = items
      .map((i) => i.confidence)
      .filter((c) => typeof c === 'number');
    const avgConf = confs.length
      ? (confs.reduce((a, b) => a + b, 0) / confs.length).toFixed(2)
      : '—';
    return { segments: items.length, totalChars, avgConf };
  }, [items]);

  const handleCopy = async () => {
    const text = items
      .map((i) => `[${msToClock(i.start_ms)}~${msToClock(i.end_ms)}] ${i.text}${phraseCopySuffix(i)}`)
      .join('\n');
    try {
      if (!navigator.clipboard?.writeText) throw new Error('clipboard unsupported');
      await navigator.clipboard.writeText(text);
      setToast('복사했어요');
    } catch {
      setToast('이 브라우저는 복사를 지원하지 않습니다');
    }
    setTimeout(() => setToast(null), 1500);
  };

  return (
    <ToolShell
      current="분석 결과"
      onHome={onHome}
      actions={(
        <button type="button" onClick={onNewFile} aria-label={backLabel}>
          ← {backLabel}
        </button>
      )}
    >
      {/* 제목 */}
      <header className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className={PAGE_TITLE}>분석 결과</h1>
          <p className="mt-1.5 truncate text-[15px] text-ward-muted">{fileName || '영상'}</p>
        </div>
        <span className="inline-flex shrink-0 items-center gap-2 rounded-full border border-[#93bba2] bg-[#eef8f1] px-3.5 py-1.5 text-[13px] font-bold text-[#14532d]">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="10" /><path d="m7 12.5 3.4 3.4 6.6-7.2" />
          </svg>
          분석 완료
        </span>
      </header>

      {/* 성능 미검증 안내 (항상 표시) + 모델 정보 */}
      <div className={`mb-4 ${NOTE}`}>
        <p>{UNSEEN_PERSON_NOTICE}</p>
        {modelLine && <p className="mt-1 break-words text-[12px] text-ward-muted">모델: {modelLine}</p>}
      </div>

      {/* 품질 경고 (낮은 프레임률 등) */}
      {notices.length > 0 && (
        <div role="status" className={`mb-4 ${NOTE_WARN}`}>
          {notices.map((w) => (
            <p key={w}>{w}</p>
          ))}
        </div>
      )}

      {/* 요약 카드 3개 */}
      <div className="mb-4 grid grid-cols-3 gap-3">
        <SummaryCard label="총 구간" value={summary.segments} />
        <SummaryCard label="총 글자" value={summary.totalChars} />
        <SummaryCard label="평균 신뢰도" value={summary.avgConf} />
      </div>

      {/* 결과 리스트 */}
      <section className={`${CARD} !py-3`} aria-label="인식 결과">
        <ResultList results={items} />
      </section>

      {/* 버튼 바 */}
      <div className="mt-5 flex flex-wrap items-center gap-2.5">
        <button type="button" onClick={handleCopy} aria-label="전체 텍스트 복사" className={`${BTN_PRIMARY} !min-h-[46px] !text-[15px]`}>
          전체 텍스트 복사
        </button>
        <button type="button" onClick={onNewFile} className={`${BTN_SECONDARY} !min-h-[46px]`}>
          {backLabel}
        </button>
        <button type="button" disabled title="준비 중 (확장 기능)" aria-label="TXT 저장 (준비 중)" className={`${BTN_SECONDARY} !min-h-[46px]`}>
          TXT 저장
        </button>
        <button type="button" disabled title="준비 중 (확장 기능)" aria-label="SRT 저장 (준비 중)" className={`${BTN_SECONDARY} !min-h-[46px]`}>
          SRT 저장
        </button>
      </div>

      {/* 복사 토스트 */}
      {toast && (
        <div
          role="status"
          className="fixed bottom-6 left-1/2 -translate-x-1/2 rounded-[10px] bg-[#111827] px-5 py-2.5 text-[15px] font-bold text-white shadow-lg"
        >
          {toast}
        </div>
      )}
    </ToolShell>
  );
}

/** 요약 카드 1개. */
function SummaryCard({ label, value }) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 rounded-[13px] border border-ward-line bg-white px-4 py-3">
      <p className="text-[13px] font-bold text-ward-muted">{label}</p>
      <p className="text-[24px] font-extrabold leading-tight tracking-[-0.03em] text-ward-ink">{value}</p>
    </div>
  );
}
