// kioskMachine.js — 키오스크 시연(#kiosk)의 주문 흐름 상태도 (순수 함수, node --test로 검사).
// 단계: idle(기다림) → recording(말하는 중) → analyzing(읽는 중) → added(담음) / removed(뺌) / confirm(후보 고르기)
//       / retry(다시 말하기) → … → done(주문 끝).
// 메뉴는 입 모양으로도, 손으로 눌러서도 담을 수 있다(PICK). 녹화·분석 중과 주문이 끝난 뒤에는 누름을 받지 않는다.

/** 단계 이름. */
export const KIOSK_PHASES = Object.freeze(['idle', 'recording', 'analyzing', 'added', 'removed', 'confirm', 'retry', 'done']);
/** 녹화 길이(초). 병실 화면과 같다. */
export const KIOSK_RECORD_SECONDS = 5;
/** 첫 주문 번호. */
export const FIRST_ORDER_NO = 101;

/** 다시 말하기 안내 문구 (사유별). */
export const KIOSK_RETRY_TEXT = Object.freeze({
  no_speech: '입 움직임이 보이지 않았어요. 메뉴 문장을 또박또박 말해 주세요.',
  lip_fail: '얼굴이 잘 보이지 않았어요. 카메라를 보고 다시 말해 주세요.',
  not_candidates: '다시 말하거나 메뉴를 눌러 주세요.',
  unsure: '어떤 메뉴인지 알아듣지 못했어요. 메뉴판의 문장을 또박또박 말하거나 메뉴를 눌러 주세요.',
  empty_cancel: '뺄 메뉴가 없어요. 먼저 메뉴를 담아 주세요.',
  empty_done: '아직 담은 메뉴가 없어요. 먼저 메뉴를 담아 주세요.',
  fallback: '알아듣지 못했어요. 다시 말하거나 메뉴를 눌러 주세요.',
});

const BUSY = Object.freeze(['recording', 'analyzing']);

/**
 * 처음 상태.
 * @param {{orderNo?: number}} [opts] 다음에 줄 주문 번호.
 * @returns {{phase:string, lines:Array<{key:string, qty:number}>, history:string[], shown:object|null,
 *   candidates:string[], message:string, nextOrderNo:number, orderNo:number|null}}
 */
export function createKioskState({ orderNo = FIRST_ORDER_NO } = {}) {
  return Object.freeze({
    phase: 'idle', lines: Object.freeze([]), history: Object.freeze([]), shown: null, candidates: Object.freeze([]),
    message: '', nextOrderNo: Number.isInteger(orderNo) ? orderNo : FIRST_ORDER_NO, orderNo: null,
  });
}

/** 다시 말하기 단계로. */
function retry(state, message) {
  return Object.freeze({ ...state, phase: 'retry', shown: null, candidates: Object.freeze([]), message });
}

/** 메뉴 하나를 담는다. */
function addItem(state, key, via) {
  const found = state.lines.some((l) => l.key === key);
  const lines = found
    ? state.lines.map((l) => (l.key === key ? Object.freeze({ key, qty: l.qty + 1 }) : l))
    : [...state.lines, Object.freeze({ key, qty: 1 })];
  return Object.freeze({
    ...state, phase: 'added', lines: Object.freeze(lines), history: Object.freeze([...state.history, key]),
    shown: Object.freeze({ key, via }), candidates: Object.freeze([]), message: '',
  });
}

/** 마지막에 담은 것을 뺀다. */
function removeLast(state, via) {
  if (!state.history.length) return retry(state, KIOSK_RETRY_TEXT.empty_cancel);
  const key = state.history[state.history.length - 1];
  const lines = state.lines
    .map((l) => (l.key === key ? Object.freeze({ key, qty: l.qty - 1 }) : l))
    .filter((l) => l.qty > 0);
  return Object.freeze({
    ...state, phase: 'removed', lines: Object.freeze(lines), history: Object.freeze(state.history.slice(0, -1)),
    shown: Object.freeze({ key, via }), candidates: Object.freeze([]), message: '',
  });
}

/** 주문을 끝낸다. */
function finish(state) {
  if (!state.lines.length) return retry(state, KIOSK_RETRY_TEXT.empty_done);
  return Object.freeze({
    ...state, phase: 'done', shown: null, candidates: Object.freeze([]), message: '',
    orderNo: state.nextOrderNo, nextOrderNo: state.nextOrderNo + 1,
  });
}

/**
 * 메뉴 줄 하나(담기·끝내기·빼기)를 실행한다.
 * @param {ReturnType<typeof createKioskState>} state
 * @param {{byKey: Map<string, {role:string}>}} menu
 * @param {string} key
 * @param {'lip'|'touch'} via
 */
function applyEntry(state, menu, key, via) {
  const entry = menu?.byKey?.get(key);
  if (!entry) return state;
  if (entry.role === 'done') return finish(state);
  if (entry.role === 'cancel') return removeLast(state, via);
  return addItem(state, key, via);
}

/**
 * 상태도 한 걸음.
 * 이벤트:
 *   START                    말하기 시작 (녹화·분석 중, 주문 끝난 뒤에는 무시)
 *   RECORD_DONE              녹화가 끝나 서버로 보냄
 *   RECORD_FAILED {message}  녹화·전송·분석 실패
 *   RESULT {decision}        kioskDecision 결과
 *   PICK {key, via?}         메뉴·후보·버튼을 손으로 누름 (후보를 눌렀으면 via:'lip')
 *   REJECT                   후보가 아니라고 함
 *   DISMISS                  안내를 닫고 기다림으로
 *   RESET                    새 주문
 * @param {ReturnType<typeof createKioskState>} state
 * @param {{type:string, [k:string]: any}} event
 * @param {{byKey: Map<string, object>}} menu
 * @returns {ReturnType<typeof createKioskState>} 바뀌지 않으면 같은 객체.
 */
export function stepKiosk(state, event, menu) {
  try {
    const busy = BUSY.includes(state.phase);
    switch (event?.type) {
      case 'START':
        if (busy || state.phase === 'done') return state;
        return Object.freeze({ ...state, phase: 'recording', shown: null, candidates: Object.freeze([]), message: '' });
      case 'RECORD_DONE':
        return state.phase === 'recording' ? Object.freeze({ ...state, phase: 'analyzing' }) : state;
      case 'RECORD_FAILED':
        if (!busy) return state;
        return retry(state, typeof event.message === 'string' && event.message ? event.message : KIOSK_RETRY_TEXT.fallback);
      case 'RESULT': {
        if (state.phase !== 'analyzing') return state;
        const d = event.decision;
        if (d?.kind === 'action' && menu?.byKey?.has(d.key)) return applyEntry(state, menu, d.key, 'lip');
        if (d?.kind === 'candidates') {
          const keys = (Array.isArray(d.keys) ? d.keys : []).filter((k, i, all) => menu?.byKey?.has(k) && all.indexOf(k) === i);
          if (keys.length) {
            return Object.freeze({ ...state, phase: 'confirm', shown: null, candidates: Object.freeze(keys.slice(0, 2)), message: '' });
          }
        }
        return retry(state, KIOSK_RETRY_TEXT[d?.reason] || KIOSK_RETRY_TEXT.fallback);
      }
      case 'PICK':
        if (busy || state.phase === 'done') return state;
        return applyEntry(state, menu, event.key, event.via === 'lip' ? 'lip' : 'touch');
      case 'REJECT':
        return state.phase === 'confirm' ? retry(state, KIOSK_RETRY_TEXT.not_candidates) : state;
      case 'DISMISS':
        if (busy || state.phase === 'done' || state.phase === 'idle') return state;
        return Object.freeze({ ...state, phase: 'idle', shown: null, candidates: Object.freeze([]), message: '' });
      case 'RESET':
        return busy ? state : createKioskState({ orderNo: state.nextOrderNo });
      default:
        return state;
    }
  } catch {
    return state;
  }
}

/**
 * 주문 내역을 화면용으로 (이름·수량·금액)과 합계.
 * @param {Array<{key:string, qty:number}>} lines
 * @param {{byKey: Map<string, {name:string, price:number}>}} menu
 * @returns {{rows:Array<{key:string, name:string, qty:number, amount:number}>, count:number, total:number}}
 */
export function orderSummary(lines, menu) {
  try {
    const rows = (Array.isArray(lines) ? lines : [])
      .map((l) => {
        const entry = menu?.byKey?.get(l.key);
        return entry ? { key: l.key, name: entry.name, qty: l.qty, amount: entry.price * l.qty } : null;
      })
      .filter(Boolean);
    return {
      rows, count: rows.reduce((n, r) => n + r.qty, 0), total: rows.reduce((n, r) => n + r.amount, 0),
    };
  } catch {
    return { rows: [], count: 0, total: 0 };
  }
}

/**
 * 지금 입 모양 주문을 시작할 수 있는지와, 못 하면 그 까닭.
 * @param {ReturnType<typeof createKioskState>} state
 * @param {{cameraReady:boolean, listReady:boolean}} env
 * @returns {{ok:boolean, reason:''|'busy'|'done'|'list'|'camera'}}
 */
export function canStartSpeaking(state, { cameraReady, listReady }) {
  if (BUSY.includes(state.phase)) return { ok: false, reason: 'busy' };
  if (state.phase === 'done') return { ok: false, reason: 'done' };
  if (!listReady) return { ok: false, reason: 'list' };
  if (!cameraReady) return { ok: false, reason: 'camera' };
  return { ok: true, reason: '' };
}
