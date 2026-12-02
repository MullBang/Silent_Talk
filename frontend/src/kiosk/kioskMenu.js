// kioskMenu.js — 키오스크 시연(#kiosk)의 메뉴 읽기, 서버 '내 목록'과 맞추기, 인식 결과 해석 (순수 함수, node --test로 검사).
// 키오스크는 병실 화면과 같은 인식 경로를 쓴다: 메뉴 문장을 '내 목록'(menu.json의 list_id) 하나로 서버에 올리고
// POST /api/record(phrase_set='ward', command_list=<list_id>)로 보낸다. 서버 코드·기준값은 그대로다.
// 고를지 말지는 병실 화면과 같은 판정(classifyWardResults → decideWard)을 쓴다. 긴급 문장이 없어 결과는
// '고름(request)'·'못 고름(not_chosen, 후보 2개)'·'말이 안 보임' 가운데 하나다.
// 못 고른 경우 1등 점수가 KIOSK_SUGGEST_MIN_SCORE 이상일 때만 "이 메뉴가 맞나요?"로 묻는다(손님이 눌러야 담긴다).

import { buildCustomCommandIndex } from '../ward/wardCommands.js';
import { normalizeListText } from '../ward/wardLists.js';
import { classifyWardResults, decideWard } from '../ward/wardResult.js';

/** menu.json 형식 이름. */
export const KIOSK_MENU_SCHEMA = 'kiosk-demo-menu-v1';
/** 메뉴 줄의 종류: item(담기) · done(주문 끝내기) · cancel(방금 담은 것 빼기). */
export const KIOSK_ROLES = Object.freeze(['item', 'done', 'cancel']);
/** 서버 목록에 넣을 분류 (화면에는 보이지 않는다. 긴급이 아닌 분류면 된다). */
export const KIOSK_LIST_CATEGORY = 'call';
/**
 * 서버가 고르지 못했을 때 후보를 보여 줄 1등 점수(토큰당) 하한. 이보다 낮으면 엉뚱한 말로 보고 추측을 내놓지 않는다.
 * 서버의 고르는 기준(1등 점수 −2.90, 차이 0.70)은 그대로다: 이 값은 '물어볼지'만 정하고, 물어본 메뉴는 손님이 눌러야 담긴다.
 * 근거(메뉴 문장을 말한 영상은 없어 기본 병실 명령 자료로 대신 봄, 작업본 oov_filter/kiosk_demo/floor_look.py):
 *   조정 참가자 P01·P03이 명령을 말한 클립 가운데 1등이 정답인 137개 중 127개가 −4.0 이상(바로 통과 74개 포함),
 *   메뉴에 없는 말 366클립 가운데 메뉴 1등 점수가 −4.0 이상인 것은 40개.
 */
export const KIOSK_SUGGEST_MIN_SCORE = -4.0;
const LIST_ID_RE = /^[A-Za-z0-9_-]{1,32}$/;

/**
 * menu.json을 화면용 메뉴로 만든다. 형식이 틀리면 오류를 던진다.
 * @param {{schema?: string, list_id?: string, title?: string, entries?: Array<object>}} json
 * @returns {{listId:string, title:string, entries:Array<object>, byKey:Map<string, object>, items:Array<object>,
 *   done:object, cancel:object}}
 */
export function buildKioskMenu(json) {
  try {
    if (json?.schema !== KIOSK_MENU_SCHEMA) throw new Error('메뉴 파일 형식이 다릅니다');
    if (typeof json.list_id !== 'string' || !LIST_ID_RE.test(json.list_id)) throw new Error('목록 ID 형식 오류');
    if (typeof json.title !== 'string' || !json.title.trim()) throw new Error('메뉴 이름이 없습니다');
    const raw = Array.isArray(json.entries) ? json.entries : [];
    const entries = raw.map((e) => {
      const ok = e && typeof e.key === 'string' && e.key && KIOSK_ROLES.includes(e.role)
        && typeof e.name === 'string' && e.name.trim() && typeof e.text === 'string' && normalizeListText(e.text);
      if (!ok) throw new Error(`메뉴 줄 형식 오류: ${JSON.stringify(e)}`);
      if (e.role === 'item' && !(Number.isInteger(e.price) && e.price >= 0)) throw new Error(`가격 오류: ${e.key}`);
      return Object.freeze({
        key: e.key, role: e.role, name: e.name.trim(), text: normalizeListText(e.text), price: e.role === 'item' ? e.price : 0,
      });
    });
    const byKey = new Map(entries.map((e) => [e.key, e]));
    if (byKey.size !== entries.length) throw new Error('메뉴 이름표(key)가 겹칩니다');
    if (new Set(entries.map((e) => e.text.replace(/ /g, ''))).size !== entries.length) throw new Error('같은 문장이 있습니다');
    const items = entries.filter((e) => e.role === 'item');
    const done = entries.filter((e) => e.role === 'done');
    const cancel = entries.filter((e) => e.role === 'cancel');
    if (items.length < 2) throw new Error('메뉴가 2개 미만입니다');
    if (done.length !== 1 || cancel.length !== 1) throw new Error('주문 끝내기·빼기 문장은 하나씩 있어야 합니다');
    return Object.freeze({
      listId: json.list_id, title: json.title.trim(), entries: Object.freeze(entries), byKey,
      items: Object.freeze(items), done: done[0], cancel: cancel[0],
    });
  } catch (err) {
    throw new Error(`키오스크 메뉴를 읽지 못했습니다: ${err.message}`);
  }
}

/**
 * 서버에 저장할 내 목록 본문 (PUT /api/ward/lists/{id}).
 * @param {ReturnType<typeof buildKioskMenu>} menu
 * @returns {{title:string, commands:Array<{text:string, display:string, category:string, emergency:boolean, cancel:boolean}>}}
 */
export function kioskListBody(menu) {
  return {
    title: menu.title,
    commands: menu.entries.map((e) => ({
      text: e.text, display: e.name, category: KIOSK_LIST_CATEGORY, emergency: false, cancel: e.role === 'cancel',
    })),
  };
}

/**
 * 서버의 목록이 지금 메뉴와 같은지 (문장·순서·취소 표시가 같고 긴급이 없어야 한다).
 * @param {any} doc GET /api/ward/lists/{id} 응답.
 * @param {ReturnType<typeof buildKioskMenu>} menu
 * @returns {boolean}
 */
export function listMatchesMenu(doc, menu) {
  try {
    const rows = Array.isArray(doc?.commands) ? doc.commands : null;
    if (!rows || doc.id !== menu.listId || rows.length !== menu.entries.length) return false;
    return rows.every((row, i) => {
      const entry = menu.entries[i];
      return row && normalizeListText(row.text) === entry.text && row.emergency === false
        && (row.cancel === true) === (entry.role === 'cancel');
    });
  } catch {
    return false;
  }
}

/**
 * 서버 목록을 어떻게 맞출지: 없으면 새로 만들고('create'), 다르면 고치고('update'), 같으면 그대로('ok').
 * @param {any|null} doc 서버 목록 (없으면 null).
 * @param {ReturnType<typeof buildKioskMenu>} menu
 * @returns {'create'|'update'|'ok'}
 */
export function kioskSyncPlan(doc, menu) {
  if (!doc) return 'create';
  return listMatchesMenu(doc, menu) ? 'ok' : 'update';
}

/**
 * 서버 목록을 인식 결과 해석용 색인으로 만든다 (서버가 붙인 명령 ID U01… → 메뉴 줄). 목록이 메뉴와 다르면 오류.
 * @param {any} doc GET /api/ward/lists/{id} 응답.
 * @param {ReturnType<typeof buildKioskMenu>} menu
 * @param {{categories: Array<{id:string, label:string}>}} base 기본 목록(commands.json, 분류 이름).
 * @returns {{index:object, byCommandId:Map<string, object>, sha256:string}}
 */
export function buildKioskIndex(doc, menu, base) {
  if (!listMatchesMenu(doc, menu)) throw new Error('서버의 키오스크 목록이 메뉴와 다릅니다');
  const index = buildCustomCommandIndex(doc, base);
  const byCommandId = new Map(index.list.map((command, i) => [command.id, menu.entries[i]]));
  return Object.freeze({ index, byCommandId, sha256: index.customList.sha256 });
}

/**
 * 인식 결과(GET /api/result의 results)를 키오스크 동작으로 바꾼다.
 * - 서버가 고른 문장(글자 규칙 통과) → {kind:'action', key}
 * - 고르지 못했지만 1등 점수가 하한 이상 → {kind:'candidates', keys} (1등, 2등 순서. 손님이 눌러 고른다)
 * - 고르지 못했고 1등 점수가 하한 미만(또는 점수를 모름) → {kind:'none', reason:'unsure'}
 * - 입 움직임·얼굴이 안 보임, 맞춰 볼 수 없음 → {kind:'none', reason}
 * @param {Array<object>|null|undefined} results
 * @param {ReturnType<typeof buildKioskIndex>} kiosk
 * @returns {{kind:'action', key:string}|{kind:'candidates', keys:string[]}|{kind:'none', reason:string}}
 */
export function kioskDecision(results, kiosk) {
  try {
    const outcome = classifyWardResults(results, kiosk.index);
    const decision = decideWard(outcome);
    const keyOf = (command) => kiosk.byCommandId.get(command?.id)?.key || null;
    if (decision.outcome === 'request' && decision.chosen) {
      const key = keyOf(decision.chosen);
      return key ? { kind: 'action', key } : { kind: 'none', reason: 'other_set' };
    }
    if (decision.outcome === 'not_chosen') {
      const score = typeof outcome.score === 'number' && Number.isFinite(outcome.score) ? outcome.score : null;
      if (score === null || score < KIOSK_SUGGEST_MIN_SCORE) return { kind: 'none', reason: 'unsure' };
      const keys = decision.candidates.map(keyOf).filter(Boolean);
      return keys.length ? { kind: 'candidates', keys } : { kind: 'none', reason: 'unaligned' };
    }
    if (decision.outcome === 'no_speech') return { kind: 'none', reason: 'no_speech' };
    if (decision.outcome === 'lip_fail') return { kind: 'none', reason: 'lip_fail' };
    return { kind: 'none', reason: decision.reason || 'empty' };
  } catch {
    return { kind: 'none', reason: 'error' };
  }
}

/**
 * 금액 표시 ("3,000원").
 * @param {number} won
 * @returns {string}
 */
export function formatWon(won) {
  const n = Number.isFinite(won) ? Math.round(won) : 0;
  return `${String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',')}원`;
}
