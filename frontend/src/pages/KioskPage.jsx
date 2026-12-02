// KioskPage.jsx — 키오스크 시연 화면(#kiosk). 병실도우미와 같은 인식 방식에 문장 목록만 카페 메뉴로 바꿔,
// 소리 없이 입 모양으로 메뉴를 말하면 그 메뉴의 그림을 크게 보여 주고 주문 내역에 담는다.
// 인식 경로는 병실 화면의 '내 목록'과 같다: 메뉴 문장을 내 목록(menu.json의 list_id)으로 서버에 올려 두고
// POST /api/record(phrase_set='ward', command_list)로 보낸다. 서버 코드·기준값·기본 명령 목록은 건드리지 않는다.
// 메뉴는 손으로 눌러서도 담을 수 있다(서버·카메라가 없어도 화면 흐름을 볼 수 있다).

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { getWardList, saveWardList } from '../api/client';
import useRecorder from '../hooks/useRecorder';
import KioskArt from '../kiosk/KioskArt';
import {
  KIOSK_RECORD_SECONDS, canStartSpeaking, createKioskState, orderSummary, stepKiosk,
} from '../kiosk/kioskMachine';
import { buildKioskIndex, buildKioskMenu, formatWon, kioskDecision, kioskListBody, kioskSyncPlan } from '../kiosk/kioskMenu';
import MENU_JSON from '../kiosk/menu.json';
import { blurAfterPointerClick } from '../record/pointerFocus';
import COMMANDS from '../ward/commands.json';
import { mirroredBoxStyle } from '../ward/faceGuide';
import useFaceGuide, { previewGeometry } from '../ward/useFaceGuide';
import { listRequestErrorMessage } from '../ward/wardLists';
import { createBeeper } from '../ward/wardSound';
import { analyzeWardRecording } from '../ward/wardUpload';
import '../ward/ui.css';
import '../kiosk/kiosk-ui.css';

const MENU = buildKioskMenu(MENU_JSON);
const CAMERA = { width: 1280, height: 720, frameRate: 30 };
/** 서버 목록 맞추기를 다시 해 보는 횟수 (두 창이 동시에 만들 때의 409 대비). */
const SYNC_ATTEMPTS = 2;

/** 화면 문구. */
const TEXT = Object.freeze({
  note: '병실도우미와 같은 입 모양 인식에 문장 목록만 카페 메뉴로 바꾼 응용 시연입니다.',
  idleTitle: '메뉴를 소리 없이 말해 보세요',
  recordingTitle: '지금 말해 주세요',
  analyzingTitle: '입 모양을 읽는 중이에요',
  retryTitle: '다시 한 번 말해 주세요',
  doneTitle: '주문이 접수되었어요',
  speak: '입 모양으로 말하기',
  speakAgain: '이어서 말하기',
  listLoading: '메뉴 문장을 인식 서버에 올리는 중이에요…',
  listError: '입 모양 주문을 쓸 수 없어요',
  listChanged: '메뉴 목록이 바뀌어 다시 맞췄어요. 한 번 더 말해 주세요.',
  timeout: '분석이 너무 오래 걸렸어요. 다시 말해 주세요.',
  touchOk: '메뉴를 손으로 눌러 담을 수는 있어요.',
  whyCamera: '카메라가 준비되면 말할 수 있어요',
  whyList: '인식 서버에 연결되면 말할 수 있어요',
  foot: '시연용 연구 시제품 · 메뉴와 가격은 예시입니다',
});

/**
 * 카메라 상태 문구.
 * @param {{status: string, error: string|null}} rec
 * @returns {string}
 */
function cameraText(rec) {
  if (!globalThis.isSecureContext) return 'localhost 주소로 열어야 카메라를 쓸 수 있습니다';
  if (rec.status === 'opening') return '카메라를 여는 중...';
  if (rec.status === 'error') return rec.error || '카메라를 쓸 수 없습니다';
  return '카메라가 꺼져 있습니다';
}

/** 첫 화면으로 (해시를 지우면 App이 화면을 바꾼다). */
function goHome() {
  try {
    globalThis.location.hash = '';
  } catch {
    /* 주소를 바꾸지 못하면 그대로 둔다 */
  }
}

/**
 * 키오스크 메뉴 목록을 서버의 내 목록과 맞춘다: 없으면 만들고, 다르면 고치고, 같으면 그대로 쓴다.
 * @returns {Promise<ReturnType<typeof buildKioskIndex>>}
 */
async function syncKioskList() {
  let lastError = null;
  for (let attempt = 0; attempt < SYNC_ATTEMPTS; attempt += 1) {
    try {
      let doc = null;
      try {
        doc = await getWardList(MENU.listId);
      } catch (err) {
        if (err?.response?.status !== 404) throw err;
      }
      const plan = kioskSyncPlan(doc, MENU);
      if (plan !== 'ok') {
        await saveWardList(MENU.listId, kioskListBody(MENU), plan === 'create' ? { create: true } : { ifMatch: doc.sha256 });
        doc = await getWardList(MENU.listId);
      }
      return buildKioskIndex(doc, MENU, COMMANDS);
    } catch (err) {
      lastError = err;
      if (err?.response?.status !== 409) break; // 409(그사이 다른 창이 만들었거나 고침)만 한 번 더 해 본다
    }
  }
  throw lastError || new Error('sync failed');
}

/**
 * 입 모양 그림 (말하기 안내).
 * @returns {JSX.Element}
 */
function MouthIcon() {
  return (
    <svg className="kiosk-mouth" width="64" height="64" viewBox="0 0 64 64" fill="none" stroke="currentColor"
      strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M8 30c8-10 16-12 24-7 8-5 16-3 24 7-8 12-16 17-24 17S16 42 8 30z" />
      <path d="M8 30c10 3 38 3 48 0" />
    </svg>
  );
}

/**
 * 키오스크 시연 화면.
 * @returns {JSX.Element}
 */
export default function KioskPage() {
  const stateRef = useRef(null);
  if (!stateRef.current) stateRef.current = createKioskState();
  const [state, setState] = useState(stateRef.current);
  const [list, setList] = useState({ status: 'loading', kiosk: null, message: '' });
  const listRef = useRef(list);
  listRef.current = list;
  const mountedRef = useRef(true);
  const syncSeqRef = useRef(0);
  const beeperRef = useRef(null);
  if (!beeperRef.current) beeperRef.current = createBeeper();

  /** 상태도에 이벤트 하나를 넣는다. */
  const dispatch = useCallback((event) => {
    const next = stepKiosk(stateRef.current, event, MENU);
    if (next !== stateRef.current) {
      stateRef.current = next;
      setState(next);
    }
    return next;
  }, []);

  /** 서버의 키오스크 목록을 맞춘다 (마지막 요청의 결과만 쓴다). */
  const syncList = useCallback(() => {
    syncSeqRef.current += 1;
    const seq = syncSeqRef.current;
    const current = () => mountedRef.current && seq === syncSeqRef.current;
    setList({ status: 'loading', kiosk: null, message: '' });
    return syncKioskList()
      .then((kiosk) => { if (current()) setList({ status: 'ready', kiosk, message: '' }); })
      .catch((err) => {
        if (current()) setList({ status: 'error', kiosk: null, message: listRequestErrorMessage(err, '메뉴 목록을 서버에 올리지 못했어요') });
      });
  }, []);

  /** 녹화가 끝나면(5초 자동 정지) 올리고 결과를 기다린다. */
  const handleRecorded = useCallback(async ({ blob, mime, meta }) => {
    if (!mountedRef.current || stateRef.current.phase !== 'recording') return;
    const kiosk = listRef.current.kiosk;
    if (!kiosk) {
      dispatch({ type: 'RECORD_FAILED', message: TEXT.listError });
      return;
    }
    dispatch({ type: 'RECORD_DONE' });
    const outcome = await analyzeWardRecording({
      blob, mime, durationMs: meta?.durationMs, commandList: MENU.listId, commandListSha256: kiosk.sha256,
      isCancelled: () => !mountedRef.current,
    });
    if (!mountedRef.current) return;
    if (outcome.kind === 'invalid') dispatch({ type: 'RECORD_FAILED', message: outcome.message });
    else if (outcome.kind === 'done') {
      const next = dispatch({ type: 'RESULT', decision: kioskDecision(outcome.results, kiosk) });
      if (next.phase === 'added' || next.phase === 'done') beeperRef.current.play('normal');
    } else if (outcome.kind === 'error' && outcome.listChanged) {
      dispatch({ type: 'RECORD_FAILED', message: TEXT.listChanged });
      syncList();
    } else if (outcome.kind === 'error' || outcome.kind === 'timeout') {
      dispatch({ type: 'RECORD_FAILED', message: outcome.kind === 'timeout' ? TEXT.timeout : outcome.message });
    }
  }, [dispatch, syncList]);

  const rec = useRecorder({ maxSeconds: KIOSK_RECORD_SECONDS, video: CAMERA, onResult: handleRecorded });
  const recRef = useRef(rec);
  recRef.current = rec;
  const { open, videoRef, status: camStatus } = rec;
  const faceGuide = useFaceGuide(videoRef, camStatus === 'ready' || camStatus === 'recording');

  // 카메라 열기 (localhost/HTTPS에서만)와 서버 목록 맞추기. 카메라 닫기는 useRecorder가 화면 이탈 때 한다.
  useEffect(() => {
    mountedRef.current = true;
    if (globalThis.isSecureContext) open();
    syncList();
    return () => {
      mountedRef.current = false;
      beeperRef.current?.close();
    };
  }, [open, syncList]);

  // 녹화 중 카메라가 끊기면 그 녹화를 실패로 끝낸다 (녹화기는 결과를 넘기지 않는다).
  useEffect(() => {
    if (camStatus === 'error' && stateRef.current.phase === 'recording') {
      dispatch({ type: 'RECORD_FAILED', message: recRef.current.error || TEXT.whyCamera });
    }
  }, [camStatus, dispatch]);

  /** 말하기 시작 (스페이스바·버튼). */
  const startSpeaking = useCallback(() => {
    const r = recRef.current;
    const env = { cameraReady: r.status === 'ready', listReady: listRef.current.status === 'ready' };
    if (!canStartSpeaking(stateRef.current, env).ok) return;
    beeperRef.current.enable().then((ok) => { if (ok) beeperRef.current.play('start'); }).catch(() => {});
    dispatch({ type: 'START' });
    r.start();
  }, [dispatch]);

  // 스페이스바 = 말하기 시작. 글자 입력 칸·선택 상자에서는 원래 동작을 둔다.
  useEffect(() => {
    const typing = (t) => Boolean(t && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)));
    const onKeyDown = (e) => {
      if (e.code !== 'Space' || typing(e.target)) return;
      e.preventDefault();
      if (!e.repeat) startSpeaking();
    };
    const onKeyUp = (e) => {
      if (e.code === 'Space' && !typing(e.target)) e.preventDefault();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [startSpeaking]);

  /** 메뉴·버튼을 손으로 누름 (via 'lip'은 인식 후보를 눌러 고른 경우). */
  const pick = useCallback((key, via = 'touch') => {
    beeperRef.current.enable().catch(() => {});
    const next = dispatch({ type: 'PICK', key, via });
    if (next.phase === 'added' || next.phase === 'done') beeperRef.current.play('normal');
  }, [dispatch]);

  const summary = useMemo(() => orderSummary(state.lines, MENU), [state.lines]);
  const cameraReady = camStatus === 'ready';
  const speak = canStartSpeaking(state, { cameraReady, listReady: list.status === 'ready' });
  const busy = state.phase === 'recording' || state.phase === 'analyzing';
  const locked = busy || state.phase === 'done';
  const remainingMs = Math.max(0, KIOSK_RECORD_SECONDS * 1000 - (rec.elapsedMs || 0));
  const advice = faceGuide.status === 'ready' ? faceGuide.advice : null;
  const adviceBox = advice?.box ? mirroredBoxStyle(advice.box, previewGeometry(videoRef.current)) : null;
  const shownEntry = state.shown ? MENU.byKey.get(state.shown.key) : null;
  const lastKey = state.phase === 'added' ? state.shown?.key : null;
  const example = MENU.items[0];

  /** 가운데 큰 칸의 내용. */
  let stage;
  if (state.phase === 'recording') {
    stage = (
      <>
        <h1>{TEXT.recordingTitle}</h1>
        <span className="kiosk-count" aria-hidden="true">{Math.ceil(remainingMs / 1000)}</span>
        <div className="kiosk-bar" role="progressbar" aria-label="남은 녹화 시간" aria-valuemin={0}
          aria-valuemax={KIOSK_RECORD_SECONDS} aria-valuenow={Math.ceil(remainingMs / 1000)}>
          <span style={{ width: `${(remainingMs / (KIOSK_RECORD_SECONDS * 1000)) * 100}%` }} />
        </div>
        <p className="kiosk-stage-sub">아래 메뉴판의 문장을 소리 없이 또박또박 말하면 돼요.</p>
      </>
    );
  } else if (state.phase === 'analyzing') {
    stage = (
      <>
        <span className="kiosk-spinner" aria-hidden="true" />
        <h1>{TEXT.analyzingTitle}</h1>
      </>
    );
  } else if ((state.phase === 'added' || state.phase === 'removed') && shownEntry) {
    const removed = state.phase === 'removed';
    stage = (
      <div className={`kiosk-result${removed ? ' is-removed' : ''}`} data-shown={shownEntry.key}>
        <KioskArt name={shownEntry.key} size={184} label={`${shownEntry.name} 그림`} className="kiosk-result-art" />
        <div className="kiosk-result-text">
          {removed
            ? <span className="kiosk-tag is-removed">주문에서 뺐어요</span>
            : <span className={`kiosk-tag${state.shown.via === 'touch' ? ' is-touch' : ''}`}>{state.shown.via === 'lip' ? '입 모양으로 주문' : '손으로 눌러 주문'}</span>}
          <h1>{shownEntry.name}</h1>
          {!removed && <span className="kiosk-price">{formatWon(shownEntry.price)} · 주문 내역에 담았어요</span>}
        </div>
      </div>
    );
  } else if (state.phase === 'confirm' && MENU.byKey.has(state.candidates[0])) {
    const first = MENU.byKey.get(state.candidates[0]);
    const second = MENU.byKey.get(state.candidates[1]) || null;
    stage = (
      <>
        <div className="kiosk-result" data-guess={first.key}>
          <KioskArt name={first.key} size={170} label={`${first.name} 그림`} className="kiosk-result-art" />
          <div className="kiosk-result-text">
            <span className="kiosk-tag is-guess">입 모양으로 읽었어요 · 확인이 필요해요</span>
            <h1>{first.name}{first.role === 'item' ? ', 맞나요?' : ' 할까요?'}</h1>
            {first.role === 'item' && <span className="kiosk-price">{formatWon(first.price)}</span>}
          </div>
        </div>
        <div className="kiosk-actions">
          <button type="button" className="kiosk-primary" data-candidate={first.key} onClick={() => pick(first.key, 'lip')}>
            {first.role === 'item' ? '네, 담아 주세요' : '네, 맞아요'}
          </button>
          {second && (
            <button type="button" className="kiosk-secondary kiosk-alt" data-candidate={second.key} onClick={() => pick(second.key, 'lip')}>
              <KioskArt name={second.key} size={34} />아니요, {second.name}
            </button>
          )}
          <button type="button" className="kiosk-secondary" onClick={() => dispatch({ type: 'REJECT' })}>{second ? '둘 다 아니에요' : '아니에요'}</button>
        </div>
      </>
    );
  } else if (state.phase === 'retry') {
    stage = (
      <>
        <h1>{TEXT.retryTitle}</h1>
        <p className="kiosk-stage-sub" role="status">{state.message}</p>
      </>
    );
  } else if (state.phase === 'done') {
    stage = (
      <>
        <KioskArt name="done" size={84} />
        <h1>{TEXT.doneTitle}</h1>
        <p className="kiosk-stage-sub">주문 번호</p>
        <span className="kiosk-orderno">{state.orderNo}</span>
        <div className="kiosk-receipt">
          <ul>
            {summary.rows.map((row) => (
              <li key={row.key}><span>{row.name} × {row.qty}</span><span>{formatWon(row.amount)}</span></li>
            ))}
          </ul>
          <div className="kiosk-total"><span>합계</span><span>{formatWon(summary.total)}</span></div>
        </div>
        <div className="kiosk-actions">
          <button type="button" className="kiosk-primary" onClick={() => dispatch({ type: 'RESET' })}>새 주문 시작</button>
        </div>
      </>
    );
  } else {
    stage = (
      <>
        <MouthIcon />
        <h1>{TEXT.idleTitle}</h1>
        <p className="kiosk-stage-sub">예) <q>{example.text}</q> 라고 말하면 {example.name} 그림이 나오고 주문에 담겨요.</p>
      </>
    );
  }

  let why = '';
  if (speak.reason === 'list') why = list.status === 'loading' ? TEXT.listLoading : `${TEXT.whyList} · ${TEXT.touchOk}`;
  else if (speak.reason === 'camera') why = `${TEXT.whyCamera} · ${TEXT.touchOk}`;

  return (
    <div className="ward-app kiosk-page" data-kiosk-phase={state.phase}>
      <div className="app-bar">
        <div className="app-brand">
          <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <rect x="2" y="2" width="28" height="24" rx="8" fill="currentColor" />
            <path d="M9 24v6l7-6" fill="currentColor" />
            <path d="M10 14h12M16 8v12" stroke="white" strokeWidth="3" strokeLinecap="round" />
          </svg>
          <div><strong>Silent Talk 키오스크</strong><span>입 모양으로 주문하는 카페</span></div>
        </div>
        <nav aria-label="화면 이동" onClick={blurAfterPointerClick}>
          <span className="app-current">응용 시연</span>
          <button type="button" disabled={busy} onClick={goHome}>처음 화면</button>
        </nav>
      </div>
      <p className="kiosk-note"><strong>키오스크 모드</strong> · {TEXT.note}</p>

      <main className="kiosk-main" onClick={blurAfterPointerClick}>
        <div className="kiosk-left">
          <section className={`kiosk-card kiosk-stage is-${state.phase}`} aria-live="polite" aria-label="주문 안내">
            {stage}
            {/* 확인을 묻는 동안에는 버튼을 늘리지 않는다 (스페이스바로는 바로 다시 말할 수 있다). */}
            {state.phase !== 'done' && state.phase !== 'confirm' && !busy && (
              <div className="kiosk-speak">
                <button type="button" className="kiosk-primary" disabled={!speak.ok} onClick={startSpeaking}>
                  {state.phase === 'idle' ? TEXT.speak : TEXT.speakAgain} <kbd>스페이스바</kbd>
                </button>
                {why && <p className="kiosk-why" role="status">{why}</p>}
              </div>
            )}
          </section>

          <section className="kiosk-card kiosk-menu" aria-labelledby="kiosk-menu-title">
            <div className="kiosk-menu-head">
              <h2 id="kiosk-menu-title">메뉴판</h2>
              <p>따옴표 안의 문장을 소리 없이 말하거나, 메뉴를 눌러 담으세요.</p>
            </div>
            <div className="kiosk-grid">
              {MENU.items.map((entry) => (
                <button key={entry.key} type="button" className={`kiosk-tile${lastKey === entry.key ? ' is-last' : ''}`}
                  data-menu={entry.key} disabled={locked} onClick={() => pick(entry.key)}>
                  <KioskArt name={entry.key} size={56} />
                  <span className="kiosk-tile-text">
                    <strong>{entry.name}</strong>
                    <span className="kiosk-tile-price">{formatWon(entry.price)}</span>
                  </span>
                  <span className="kiosk-say">{entry.text}</span>
                </button>
              ))}
            </div>
          </section>
        </div>

        <div className="kiosk-side">
          <section className="kiosk-card kiosk-camera" aria-label="카메라">
            <div className="kiosk-camera-head">
              <h2>카메라</h2>
              <span className={`kiosk-dot${camStatus === 'recording' ? ' is-rec' : (cameraReady ? ' is-ready' : '')}`} aria-hidden="true" />
            </div>
            <div className="kiosk-preview">
              <video ref={videoRef} playsInline muted />
              {adviceBox && <span aria-hidden="true" className={`kiosk-face-box is-${advice.tone}`} style={adviceBox} />}
              {camStatus !== 'ready' && camStatus !== 'recording' && <div className="kiosk-preview-msg">{cameraText(rec)}</div>}
            </div>
            {camStatus === 'error' && globalThis.isSecureContext && (
              <button type="button" className="kiosk-secondary" onClick={() => open()}>카메라 다시 열기</button>
            )}
            {advice
              ? <p role="status" data-face-advice={advice.state} className={`kiosk-advice is-${advice.tone}`}>{advice.text}</p>
              : <p className="kiosk-hint">얼굴과 입이 화면 가운데에 보이도록 맞춰 주세요. 한 번에 {KIOSK_RECORD_SECONDS}초 동안 찍어요.</p>}
            {list.status === 'loading' && <p className="kiosk-list-status" role="status">{TEXT.listLoading}</p>}
            {list.status === 'error' && (
              <p className="kiosk-list-status" role="alert">
                {TEXT.listError}: {list.message}
                <button type="button" onClick={syncList}>다시 연결</button>
              </p>
            )}
          </section>

          <section className="kiosk-card kiosk-order" aria-labelledby="kiosk-order-title">
            <h2 id="kiosk-order-title">주문 내역 {summary.count > 0 && <span>({summary.count})</span>}</h2>
            {summary.rows.length === 0
              ? <p className="kiosk-order-empty">아직 담은 메뉴가 없어요.</p>
              : (
                <ul>
                  {summary.rows.map((row) => (
                    <li key={row.key} data-order={row.key}>
                      <KioskArt name={row.key} size={30} />
                      <span>{row.name}</span>
                      <span className="kiosk-qty">× {row.qty}</span>
                      <span className="kiosk-amount">{formatWon(row.amount)}</span>
                    </li>
                  ))}
                </ul>
              )}
            <div className="kiosk-total"><span>합계</span><span data-total>{formatWon(summary.total)}</span></div>
            <div className="kiosk-order-buttons">
              <button type="button" className="kiosk-secondary" disabled={locked || summary.count === 0} onClick={() => pick(MENU.cancel.key)}>
                {MENU.cancel.name}<span className="kiosk-say">{MENU.cancel.text}</span>
              </button>
              <button type="button" className="kiosk-secondary kiosk-finish" disabled={locked || summary.count === 0} onClick={() => pick(MENU.done.key)}>
                {MENU.done.name}<span className="kiosk-say">{MENU.done.text}</span>
              </button>
            </div>
          </section>
        </div>
      </main>
      <p className="kiosk-foot">{TEXT.foot}</p>
    </div>
  );
}
