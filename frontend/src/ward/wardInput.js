// wardInput.js — 스위치 입력 판정 순수 함수 (node --test로 검사).
// 환자 화면은 아무 키·포인터를 스위치로 받는다. 보조공학 스위치·발판은 보통 키보드 신호를 보낸다.
// 단, 설정·연습 버튼처럼 data-no-switch 안의 조작, 글자 입력 칸, 브라우저 단축키는 스위치로 치지 않는다.
// 간호사 창에서 환자 창으로 넘기는 키는 forwardIsSwitch로 한 번 더 거른다(목록 이동 키 제외).

/** 스위치로 치지 않는 키 (포커스 이동·보조 키·새로 고침·전체 화면·개발자 도구·한/영·화면 찍기). */
export const NON_SWITCH_KEYS = Object.freeze([
  'Tab', 'Shift', 'Control', 'Alt', 'AltGraph', 'Meta', 'OS', 'CapsLock', 'NumLock', 'ScrollLock', 'Escape',
  'ContextMenu', 'F5', 'F11', 'F12', 'Unidentified',
  'HangulMode', 'HanjaMode', 'PrintScreen', 'Pause', 'Power', 'Sleep', 'WakeUp', 'Fn', 'FnLock',
  'VolumeUp', 'VolumeDown', 'VolumeMute',
]);

/**
 * 컴퓨터를 조작하는 기능 키인지: F1~F24, 소리(Audio…)·재생(Media…)·밝기(Brightness…)·프로그램 실행(Launch…)·
 * 브라우저 이동(Browser…) 키. 시연 중 소리를 줄이려고 누른 키가 스위치(세 번이면 긴급 호출)로 세어지지 않게 한다.
 * 방향키·PageDown 같은 이동 키는 보조 스위치가 보내는 키일 수 있어 그대로 스위치로 둔다.
 * @param {string|undefined} key KeyboardEvent.key
 * @returns {boolean}
 */
export function isMachineControlKey(key) {
  try {
    const k = String(key || '');
    return /^F([1-9]|1[0-9]|2[0-4])$/.test(k) || /^(Audio|Media|Brightness|Launch|Browser)[A-Z]/.test(k);
  } catch {
    return false;
  }
}

const INTERACTIVE_TAGS = ['BUTTON', 'A', 'INPUT', 'SELECT', 'TEXTAREA', 'SUMMARY', 'OPTION', 'LABEL'];

/**
 * 글자 입력 중인 칸인지.
 * @param {any} target
 * @returns {boolean}
 */
export function isEditableTarget(target) {
  try {
    const tag = String(target?.tagName || '').toUpperCase();
    return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || target?.isContentEditable === true;
  } catch {
    return false;
  }
}

/**
 * data-no-switch 영역 안인지.
 * @param {any} target
 * @returns {boolean}
 */
export function insideNoSwitch(target) {
  try {
    return typeof target?.closest === 'function' && !!target.closest('[data-no-switch]');
  } catch {
    return false;
  }
}

/**
 * 키 입력이 스위치 누름인지.
 * @param {{key?: string, ctrlKey?: boolean, metaKey?: boolean, altKey?: boolean, target?: any}} event
 * @returns {boolean}
 */
export function keyIsSwitch(event) {
  try {
    if (!event) return false;
    if (NON_SWITCH_KEYS.includes(event.key) || isMachineControlKey(event.key)) return false;
    if (event.ctrlKey || event.metaKey || event.altKey) return false; // 브라우저 단축키
    const target = event.target;
    if (isEditableTarget(target)) return false;
    const tag = String(target?.tagName || '').toUpperCase();
    if (insideNoSwitch(target) && INTERACTIVE_TAGS.includes(tag)) return false; // 설정 버튼은 키보드로도 쓸 수 있게
    return true;
  } catch {
    return false;
  }
}

/** 간호사 창에서 환자 창으로 넘기지 않는 키: 카드 목록을 키보드로 넘겨 보는 이동 키. */
export const NURSE_NON_FORWARD_KEYS = Object.freeze([
  'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'PageUp', 'PageDown', 'Home', 'End',
]);

/**
 * 간호사 창에 들어온 키를 환자 창의 스위치 누름으로 넘길지. 스위치 판정에 더해 이동 키는 넘기지 않는다
 * (간호사가 목록을 키보드로 넘기다가 환자 화면의 녹화·취소·선택이 일어나지 않게, 이동 키 스크롤도 그대로 둔다).
 * @param {{key?: string, ctrlKey?: boolean, metaKey?: boolean, altKey?: boolean, target?: any}} event
 * @returns {boolean}
 */
export function forwardIsSwitch(event) {
  try {
    if (!event || NURSE_NON_FORWARD_KEYS.includes(event.key)) return false;
    return keyIsSwitch(event);
  } catch {
    return false;
  }
}

/**
 * 포인터가 페이지 스크롤바 위를 눌렀는지. 페이지 스크롤바를 누르면 pointerdown의 target이 html이고,
 * 누른 자리가 스크롤바를 뺀 창 너비·높이(clientWidth·clientHeight) 바깥이다.
 * 좌표를 알 수 없거나 다른 요소를 누른 경우는 false다(스위치 누름을 놓치지 않게 좁게 판정한다).
 * @param {{target?: any, clientX?: number, clientY?: number}} event
 * @param {{root?: any}} [deps] 테스트용: 페이지 전체 스크롤 영역(document.documentElement).
 * @returns {boolean}
 */
export function pointerOnScrollbar(event, deps = {}) {
  try {
    const target = event?.target;
    const x = event?.clientX;
    const y = event?.clientY;
    if (!target || !Number.isFinite(x) || !Number.isFinite(y)) return false;
    const root = deps.root || (typeof document !== 'undefined' ? document.documentElement : null);
    if (!root || target !== root) return false;
    if (!(root.clientWidth > 0) || !(root.clientHeight > 0)) return false;
    return x >= root.clientWidth || y >= root.clientHeight;
  } catch {
    return false;
  }
}

/**
 * 포인터(마우스·터치·펜) 누름이 스위치 누름인지. 마우스는 왼쪽 버튼만. 스크롤바를 누른 것은 스위치가 아니다.
 * @param {{button?: number, pointerType?: string, target?: any, clientX?: number, clientY?: number}} event
 * @param {{root?: any}} [deps] 테스트용 (pointerOnScrollbar에 넘긴다).
 * @returns {boolean}
 */
export function pointerIsSwitch(event, deps = {}) {
  try {
    if (!event) return false;
    if (event.pointerType === 'mouse' && event.button !== 0) return false;
    if (typeof event.button === 'number' && event.button > 0) return false;
    if (pointerOnScrollbar(event, deps)) return false;
    return !insideNoSwitch(event.target);
  } catch {
    return false;
  }
}

/**
 * 스위치 누름을 언제 셀지. 마우스·펜은 누르는 순간('down'), 손가락은 뗄 때('up') 센다.
 * 손가락으로 화면을 밀어 넘길 때는 브라우저가 누름을 취소(pointercancel)하므로, 뗄 때 세면 화면 밀기가 스위치로 세어지지 않는다.
 * 손가락을 떼지 않고 민 정도(떨림)는 취소되지 않으므로 그대로 누름으로 센다.
 * @param {{pointerType?: string}} event
 * @returns {'down'|'up'}
 */
export function pointerPressMoment(event) {
  return event?.pointerType === 'touch' ? 'up' : 'down';
}
