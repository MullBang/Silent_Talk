// wardHome.test.js — 환자 화면의 '처음 화면' 버튼 검사 (node --test): 떠나도 되는 조건과, 머리띠·환자 화면이 그 조건으로 막는지.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { buildCommandIndex } from '../src/ward/wardCommands.js';
import {
  WARD_TEXT, createWardState, enrollOpenBlockReason, homeOpenBlockReason, stepWard,
} from '../src/ward/wardMachine.js';

const src = (rel) => readFileSync(new URL(rel, import.meta.url), 'utf8');
const INDEX = buildCommandIndex(JSON.parse(src('../src/ward/commands.json')));

test('환자 화면에서 처음 화면으로: 대기 중이고 확인 안 된 긴급 알림이 없을 때만 (등록 화면 열기와 같은 조건)', () => {
  const s0 = createWardState({ index: INDEX, sessionKey: 'h' });
  assert.equal(homeOpenBlockReason(s0), null, '대기 중이면 갈 수 있다');
  const rec = stepWard(s0, { type: 'PRESS', at: 1_000_000 }).state;
  assert.equal(rec.phase, 'recording');
  assert.equal(homeOpenBlockReason(rec), WARD_TEXT.homeBusy, '녹화 중에는 막는다');
  for (const phase of ['analyzing', 'confirm', 'scan']) {
    assert.equal(homeOpenBlockReason({ ...s0, phase }), WARD_TEXT.homeBusy, `${phase} 중에는 막는다`);
  }
  const card = { id: 'h-1', kind: 'emergency_possible', acked: false, createdAt: 1 };
  const alarmed = { ...s0, cards: { [card.id]: card }, cardOrder: [card.id] };
  assert.equal(homeOpenBlockReason(alarmed), WARD_TEXT.homeAlarmOpen, '확인 안 된 긴급 알림이 있으면 막는다');
  assert.equal(homeOpenBlockReason({ ...alarmed, cards: { [card.id]: { ...card, acked: true } } }), null, '간호사가 확인하면 갈 수 있다');
  assert.equal(homeOpenBlockReason({ ...alarmed, cards: { [card.id]: { ...card, kind: 'request' } } }), null, '일반 카드는 막지 않는다');
  assert.equal(homeOpenBlockReason(null), null);
  // 등록 화면 열기와 막는 경우가 같다(문구만 다르다).
  for (const s of [s0, rec, alarmed]) assert.equal(!!homeOpenBlockReason(s), !!enrollOpenBlockReason(s));
  assert.match(WARD_TEXT.homeBusy, /처음 화면/);
  assert.match(WARD_TEXT.homeAlarmOpen, /처음 화면/);
});

test('머리띠: 처음 화면 버튼은 환자·등록·목록 화면에 있고 간호사 화면에는 없다', () => {
  const shell = src('../src/ward/WardShell.jsx');
  assert.match(shell, /\(view === 'ward' \|\| view === 'enroll' \|\| view === 'lists'\) && \(/, '환자 화면에도 보인다');
  assert.doesNotMatch(shell, /view === 'nurse' \|\| view === 'ward' \|\| view === 'enroll'/);
  assert.match(shell, /export const HOME_LOCK_EVENT = 'ward-ui-home-lock'/);
  assert.match(shell, /window\.addEventListener\(HOME_LOCK_EVENT, onHomeLock\)/, '환자 화면의 막음을 듣는다');
  assert.match(shell, /disabled=\{homeBlocked\}[\s\S]{0,120}onClick=\{goHome\}>처음 화면</, '막혀 있으면 누를 수 없다');
  assert.match(shell, /setHomeLock\(\{ locked: false, reason: '' \}\);/, '화면이 바뀌면 막음을 푼다');
  assert.match(shell, /<nav[^>]*data-no-switch/, '버튼 묶음은 스위치 누름으로 치지 않는다');
});

test('환자 화면: 처음 화면 막음을 알리고, 누른 순간에도 다시 본다', () => {
  const ward = src('../src/pages/WardPage.jsx');
  assert.match(ward, /const homeBlocked = homeOpenBlockReason\(machine\);/);
  assert.match(ward, /new CustomEvent\(HOME_LOCK_EVENT, \{ detail \}\)[\s\S]{0,80}locked: !!homeBlocked, reason: homeBlocked \|\| ''/);
  assert.match(ward, /return \(\) => announce\(\{ locked: false, reason: '' \}\);\s*\}, \[homeBlocked\]\);/, '화면을 내리면 막음을 푼다');
  assert.match(ward, /if \(homeOpenBlockReason\(machineRef\.current\)\) e\.preventDefault\(\);/, '떠나기 직전에 지금 상태로 다시 확인');
  assert.match(ward, /window\.addEventListener\(BEFORE_LEAVE_EVENT, onBeforeLeave\)/);
});
