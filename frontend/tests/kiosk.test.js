// kiosk.test.js — 키오스크 응용 시연(#kiosk) 검사 (node --test): 메뉴 파일·서버 목록 맞추기·결과 해석·주문 흐름·그림·화면 연결.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import {
  FIRST_ORDER_NO, KIOSK_RETRY_TEXT, canStartSpeaking, createKioskState, orderSummary, stepKiosk,
} from '../src/kiosk/kioskMachine.js';
import {
  KIOSK_MENU_SCHEMA, KIOSK_SUGGEST_MIN_SCORE, buildKioskIndex, buildKioskMenu, formatWon, kioskDecision, kioskListBody, kioskSyncPlan, listMatchesMenu,
} from '../src/kiosk/kioskMenu.js';
import { GOOD_SYLLABLES, GOOD_TOKENS, olkavsTokenCount, quickTextProblem, syllableCount } from '../src/ward/wardLists.js';

const src = (rel) => readFileSync(new URL(rel, import.meta.url), 'utf8');
const MENU_JSON = JSON.parse(src('../src/kiosk/menu.json'));
const COMMANDS = JSON.parse(src('../src/ward/commands.json'));
const MENU = buildKioskMenu(MENU_JSON);
const SHA = 'a'.repeat(64);

/** 서버가 돌려줄 목록 모양 (명령 ID는 서버가 U01부터 붙인다). */
const serverDoc = (over = {}) => ({
  schema: 'ward-custom-list-v1', id: MENU.listId, title: MENU.title, sha256: SHA,
  commands: kioskListBody(MENU).commands.map((c, i) => ({ id: `U${String(i + 1).padStart(2, '0')}`, ...c })),
  checks: { errors: [], warnings: [] },
  ...over,
});
const KIOSK = buildKioskIndex(serverDoc(), MENU, COMMANDS);
const result = (phrase) => [{
  start_ms: 0, end_ms: 5000, text: 'x', confidence: 0.8, raw_score: -1,
  phrase: { set: 'ward', list: { id: MENU.listId, sha256: SHA }, score: -1.2, margin: 1.5, runner_up_id: 'U02', accepted: true, ...phrase },
}];
const run = (events, start = createKioskState()) => events.reduce((s, e) => stepKiosk(s, e, MENU), start);

test('메뉴 파일: 메뉴 8개 + 주문 끝내기 + 빼기, 사용자가 든 예시 문장이 첫 줄', () => {
  assert.equal(MENU_JSON.schema, KIOSK_MENU_SCHEMA);
  assert.equal(MENU.items.length, 8);
  assert.equal(MENU.entries.length, 10);
  assert.equal(MENU.entries[0].text, '아이스 아메리카노 하나요');
  assert.equal(MENU.entries[0].name, '아이스 아메리카노');
  assert.equal(MENU.done.role, 'done');
  assert.equal(MENU.cancel.role, 'cancel');
  assert.ok(MENU.items.every((e) => e.price > 0));
});

test('메뉴 문장은 내 목록 규칙을 지킨다: 한글과 띄어쓰기만, 권장 음절·토큰 범위 안', () => {
  for (const e of MENU.entries) {
    assert.equal(quickTextProblem(e.text), null, e.text);
    const syl = syllableCount(e.text);
    const tok = olkavsTokenCount(e.text);
    assert.ok(syl >= GOOD_SYLLABLES[0] && syl <= GOOD_SYLLABLES[1], `${e.text}: ${syl}음절`);
    assert.ok(tok >= GOOD_TOKENS[0] && tok <= GOOD_TOKENS[1], `${e.text}: ${tok}토큰`);
    assert.ok(e.name.length <= 30, e.name);
  }
});

test('메뉴 파일 형식이 틀리면 읽지 않는다', () => {
  assert.throws(() => buildKioskMenu({ ...MENU_JSON, schema: 'x' }), /키오스크 메뉴/);
  assert.throws(() => buildKioskMenu({ ...MENU_JSON, list_id: '../x' }), /목록 ID/);
  assert.throws(() => buildKioskMenu({ ...MENU_JSON, entries: MENU_JSON.entries.filter((e) => e.role !== 'done') }), /하나씩/);
  const dup = MENU_JSON.entries.map((e, i) => (i === 1 ? { ...e, text: '아이스  아메리카노 하나요' } : e));
  assert.throws(() => buildKioskMenu({ ...MENU_JSON, entries: dup }), /같은 문장/);
  const noPrice = MENU_JSON.entries.map((e, i) => (i === 0 ? { ...e, price: undefined } : e));
  assert.throws(() => buildKioskMenu({ ...MENU_JSON, entries: noPrice }), /가격/);
});

test('서버에 올릴 목록: 긴급 없음, 빼기 문장만 취소 표시', () => {
  const body = kioskListBody(MENU);
  assert.equal(body.title, '키오스크 시연 메뉴');
  assert.equal(body.commands.length, 10);
  assert.ok(body.commands.every((c) => c.emergency === false && c.category === 'call'));
  assert.deepEqual(body.commands.filter((c) => c.cancel).map((c) => c.text), [MENU.cancel.text]);
  assert.equal(body.commands[0].display, '아이스 아메리카노');
});

test('서버 목록 맞추기: 없으면 만들고, 다르면 고치고, 같으면 그대로', () => {
  assert.equal(kioskSyncPlan(null, MENU), 'create');
  assert.equal(kioskSyncPlan(serverDoc(), MENU), 'ok');
  const edited = serverDoc();
  edited.commands[2] = { ...edited.commands[2], text: '딸기 스무디 하나 주문할게요' };
  assert.equal(kioskSyncPlan(edited, MENU), 'update');
  assert.equal(listMatchesMenu(serverDoc({ commands: serverDoc().commands.slice(0, 9) }), MENU), false);
  assert.equal(listMatchesMenu(serverDoc({ id: 'other' }), MENU), false);
  assert.throws(() => buildKioskIndex(edited, MENU, COMMANDS), /메뉴와 다릅니다/);
});

test('결과 해석: 서버가 고른 문장은 바로 담고, 못 고르면 후보 둘, 말이 안 보이면 다시', () => {
  assert.deepEqual(kioskDecision(result({ id: 'U01' }), KIOSK), { kind: 'action', key: 'iced_americano' });
  assert.deepEqual(kioskDecision(result({ id: 'U09' }), KIOSK), { kind: 'action', key: 'done' });
  assert.deepEqual(kioskDecision(result({ id: 'U10' }), KIOSK), { kind: 'action', key: 'cancel' });
  assert.deepEqual(
    kioskDecision(result({ id: 'U03', runner_up_id: 'U06', accepted: false, margin: 0.2 }), KIOSK),
    { kind: 'candidates', keys: ['strawberry_smoothie', 'cheesecake'] },
  );
  // 못 골랐고 1등 점수가 하한보다 낮으면(엉뚱한 말) 추측을 내놓지 않는다. 하한과 같으면 묻는다.
  assert.deepEqual(kioskDecision(result({ id: 'U05', runner_up_id: 'U01', accepted: false, score: -5.31, margin: 0.36 }), KIOSK),
    { kind: 'none', reason: 'unsure' });
  assert.equal(kioskDecision(result({ id: 'U05', accepted: false, score: KIOSK_SUGGEST_MIN_SCORE, margin: 0.1 }), KIOSK).kind, 'candidates');
  assert.equal(kioskDecision(result({ id: 'U05', accepted: false, score: null, margin: null }), KIOSK).reason, 'unsure');
  // 서버가 고른 문장은 점수와 관계없이 담는다(고르는 기준은 서버 것 그대로).
  assert.equal(kioskDecision(result({ id: 'U05', accepted: true, score: -2.9, margin: 0.7 }), KIOSK).kind, 'action');
  assert.deepEqual(kioskDecision([{ text: '[발화 없음]' }], KIOSK), { kind: 'none', reason: 'no_speech' });
  // 다른 판(sha256)의 목록 결과·기본 목록 결과·목록 밖 ID는 쓰지 않는다.
  assert.equal(kioskDecision(result({ id: 'U01', list: { id: MENU.listId, sha256: 'b'.repeat(64) } }), KIOSK).kind, 'none');
  assert.equal(kioskDecision(result({ id: 'W05', list: undefined }), KIOSK).kind, 'none');
  assert.equal(kioskDecision(result({ id: 'U11' }), KIOSK).kind, 'none');
  assert.equal(kioskDecision(null, KIOSK).kind, 'none');
});

test('주문 흐름: 말하기 → 읽는 중 → 그림과 함께 담김', () => {
  let s = run([{ type: 'START' }]);
  assert.equal(s.phase, 'recording');
  assert.equal(stepKiosk(s, { type: 'START' }, MENU), s, '녹화 중에는 다시 시작하지 않는다');
  assert.equal(stepKiosk(s, { type: 'PICK', key: 'cookie' }, MENU), s, '녹화 중에는 누름을 받지 않는다');
  s = run([{ type: 'RECORD_DONE' }], s);
  assert.equal(s.phase, 'analyzing');
  s = run([{ type: 'RESULT', decision: { kind: 'action', key: 'iced_americano' } }], s);
  assert.equal(s.phase, 'added');
  assert.deepEqual(s.shown, { key: 'iced_americano', via: 'lip' });
  assert.deepEqual(s.lines, [{ key: 'iced_americano', qty: 1 }]);
  // 같은 메뉴를 한 번 더(손으로) → 수량 2
  s = run([{ type: 'PICK', key: 'iced_americano' }], s);
  assert.deepEqual(s.lines, [{ key: 'iced_americano', qty: 2 }]);
  assert.equal(s.shown.via, 'touch');
  const sum = orderSummary(s.lines, MENU);
  assert.deepEqual(sum, { rows: [{ key: 'iced_americano', name: '아이스 아메리카노', qty: 2, amount: 6000 }], count: 2, total: 6000 });
});

test('주문 흐름: 후보 고르기, 빼기, 주문 끝내기, 새 주문', () => {
  let s = run([{ type: 'START' }, { type: 'RECORD_DONE' },
    { type: 'RESULT', decision: { kind: 'candidates', keys: ['cheesecake', 'cookie', 'cookie', 'nope'] } }]);
  assert.equal(s.phase, 'confirm');
  assert.deepEqual(s.candidates, ['cheesecake', 'cookie']);
  s = run([{ type: 'PICK', key: 'cookie', via: 'lip' }], s);
  assert.equal(s.phase, 'added');
  assert.deepEqual(s.shown, { key: 'cookie', via: 'lip' });
  s = run([{ type: 'PICK', key: 'croissant' }], s);
  assert.deepEqual(s.history, ['cookie', 'croissant']);
  // 입 모양으로 "빼기" → 마지막에 담은 크루아상이 빠진다
  s = run([{ type: 'START' }, { type: 'RECORD_DONE' }, { type: 'RESULT', decision: { kind: 'action', key: 'cancel' } }], s);
  assert.equal(s.phase, 'removed');
  assert.equal(s.shown.key, 'croissant');
  assert.deepEqual(s.lines, [{ key: 'cookie', qty: 1 }]);
  // 주문 끝내기 → 주문 번호, 누름·말하기를 받지 않는다
  s = run([{ type: 'PICK', key: 'done' }], s);
  assert.equal(s.phase, 'done');
  assert.equal(s.orderNo, FIRST_ORDER_NO);
  assert.equal(stepKiosk(s, { type: 'PICK', key: 'cookie' }, MENU), s);
  assert.equal(stepKiosk(s, { type: 'START' }, MENU), s);
  assert.equal(canStartSpeaking(s, { cameraReady: true, listReady: true }).reason, 'done');
  s = run([{ type: 'RESET' }], s);
  assert.equal(s.phase, 'idle');
  assert.deepEqual(s.lines, []);
  assert.equal(run([{ type: 'PICK', key: 'cookie' }, { type: 'PICK', key: 'done' }], s).orderNo, FIRST_ORDER_NO + 1);
});

test('주문 흐름: 담은 것이 없을 때 빼기·끝내기, 못 알아들음, 실패', () => {
  let s = run([{ type: 'PICK', key: 'cancel' }]);
  assert.equal(s.phase, 'retry');
  assert.equal(s.message, KIOSK_RETRY_TEXT.empty_cancel);
  s = run([{ type: 'PICK', key: 'done' }]);
  assert.equal(s.message, KIOSK_RETRY_TEXT.empty_done);
  s = run([{ type: 'START' }, { type: 'RECORD_DONE' }, { type: 'RESULT', decision: { kind: 'none', reason: 'no_speech' } }]);
  assert.equal(s.message, KIOSK_RETRY_TEXT.no_speech);
  s = run([{ type: 'START' }, { type: 'RECORD_DONE' }, { type: 'RESULT', decision: { kind: 'none', reason: 'unsure' } }]);
  assert.equal(s.message, KIOSK_RETRY_TEXT.unsure);
  s = run([{ type: 'START' }, { type: 'RECORD_DONE' }, { type: 'RESULT', decision: { kind: 'none', reason: 'unaligned' } }]);
  assert.equal(s.message, KIOSK_RETRY_TEXT.fallback);
  s = run([{ type: 'START' }, { type: 'RECORD_FAILED', message: '서버에 연결할 수 없습니다.' }]);
  assert.equal(s.phase, 'retry');
  assert.equal(s.message, '서버에 연결할 수 없습니다.');
  s = run([{ type: 'START' }, { type: 'RECORD_DONE' }, { type: 'RESULT', decision: { kind: 'candidates', keys: ['cookie'] } }, { type: 'REJECT' }]);
  assert.equal(s.message, KIOSK_RETRY_TEXT.not_candidates);
  assert.equal(run([{ type: 'DISMISS' }], s).phase, 'idle');
  // 분석 중이 아닐 때 온 결과는 버린다
  const idle = createKioskState();
  assert.equal(stepKiosk(idle, { type: 'RESULT', decision: { kind: 'action', key: 'cookie' } }, MENU), idle);
});

test('말하기 시작 조건: 목록과 카메라가 준비돼야 한다', () => {
  const idle = createKioskState();
  assert.deepEqual(canStartSpeaking(idle, { cameraReady: true, listReady: true }), { ok: true, reason: '' });
  assert.equal(canStartSpeaking(idle, { cameraReady: true, listReady: false }).reason, 'list');
  assert.equal(canStartSpeaking(idle, { cameraReady: false, listReady: true }).reason, 'camera');
  assert.equal(canStartSpeaking(run([{ type: 'START' }]), { cameraReady: true, listReady: true }).reason, 'busy');
});

test('금액 표시', () => {
  assert.equal(formatWon(3000), '3,000원');
  assert.equal(formatWon(0), '0원');
  assert.equal(formatWon(1234567), '1,234,567원');
});

test('모든 메뉴 줄에 그림이 있고, 화면이 첫 화면·주소에 연결돼 있다', () => {
  const art = src('../src/kiosk/KioskArt.jsx');
  for (const e of MENU.entries) assert.match(art, new RegExp(`\\n  ${e.key}: \\(`), `${e.key} 그림`);
  const app = src('../src/App.jsx');
  assert.match(app, /'#kiosk': 'kiosk'/);
  assert.match(app, /view === 'kiosk'\) return <KioskPage \/>/);
  assert.match(src('../src/pages/HomePage.jsx'), /href: '#kiosk'/);
  const page = src('../src/pages/KioskPage.jsx');
  // 인식은 내 목록 경로로 보낸다(서버·기준값을 따로 두지 않는다).
  assert.match(page, /analyzeWardRecording\(\{[\s\S]*commandList: MENU\.listId, commandListSha256: kiosk\.sha256/);
  assert.doesNotMatch(page, /enrollProfile/);
});
