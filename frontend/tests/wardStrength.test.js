// wardStrength.test.js — 긴급 가능성의 세기(강·약) 검사 (node --test).
// 판정표(outcome)는 그대로이고, 긴급 가능성 카드만 '강'(지금과 같은 알림)과 '약'(조용한 카드)으로 나뉘는지 본다.
// 값은 모두 손으로 쓴 합성 값이다(사람 자료 없음).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { nurseSummary, nurseTitle, notificationFor, visibleNurseCards } from '../src/ward/nursePresentation.js';
import { buildCommandIndex } from '../src/ward/wardCommands.js';
import { createWardState, stepWard, wardView } from '../src/ward/wardMachine.js';
import { PRACTICE_OOV_RULE, practiceResults } from '../src/ward/wardPractice.js';
import { classifyWardResults, decideWard, parseOov, possibleStrength } from '../src/ward/wardResult.js';
import {
  WEAK_POSSIBLE_NOTE, cardHeadline, cardLabel, cardStrengthNote, hasOpenAlarm, isAlarmCard, isWeakPossible, restoreNurseCards,
  serializeNurseCards, upsertNurseCard,
} from '../src/ward/wardStore.js';

const commands = JSON.parse(readFileSync(new URL('../src/ward/commands.json', import.meta.url), 'utf8'));
const INDEX = buildCommandIndex(commands);
const FIXTURE = JSON.parse(readFileSync(new URL('./fixtures/ward_decision_cases.json', import.meta.url), 'utf8'));
const RULE = { min_margin: 0.7, min_score: -2.9, possible_min_score: null, enroll_max_distance: 0.26 };
const OOV_RULE = { min_lr_frame: -0.6272, enroll_alarm_distance: 0.34 };
const T0 = 3_000_000;

/** 거르기 점수 칸. */
const oovOf = (lrFrame, rule = OOV_RULE) => ({ version: 'ward-oov-1', frames: 100, free_total: -40, lr_frame: lrFrame, rule });

/** 등록 비교 결과 (match). */
function match(top, distance, phraseId, extra = {}) {
  const within = distance <= RULE.enroll_max_distance;
  return {
    mode: 'match', profile: 'demo01', status: 'ok', count: 20, top_id: top, distance, runner_up_id: 'W12', runner_up_distance: 0.5,
    distances: { [top]: distance }, max_distance: RULE.enroll_max_distance, within, agree: top === phraseId,
    accepted: within && top === phraseId, ...extra,
  };
}

/** 서버 결과 한 건. */
function result({ top, runner = null, margin = 0.1, score = -3.9, accepted = false, enroll = undefined, oov = undefined }) {
  const phrase = {
    id: top, text: INDEX.byId.get(top)?.text || '', score, margin, runner_up_id: runner, accepted, set: 'ward', rule: { ...RULE },
  };
  if (oov !== undefined) phrase.oov = oov;
  return [{ start_ms: 0, end_ms: 5000, text: 'x', confidence: 0.8, raw_score: -1, phrase, ...(enroll ? { enroll } : {}) }];
}

const decide = (results, index = INDEX) => decideWard(classifyWardResults(results, index));

/** 결과 하나를 상태도에 넣는다. */
function run(results) {
  const r = stepWard(createWardState({ index: INDEX, sessionKey: 's' }), { type: 'SIMULATE', at: T0, results });
  return { state: r.state, sent: r.effects.filter((e) => e.type === 'SEND_CARD').map((e) => e.card) };
}

test('parseOov: 기준값 두 개가 숫자일 때만 읽고, 숫자가 아닌 점수는 버린다', () => {
  assert.equal(parseOov(undefined), null);
  assert.equal(parseOov({ lr_frame: { W04: -1 } }), null, '기준값이 없으면 쓰지 않는다');
  assert.equal(parseOov(oovOf({ W04: -1 }, { min_lr_frame: 'x', enroll_alarm_distance: 0.34 })), null);
  assert.deepEqual(parseOov(oovOf({ W04: -1.3, W05: 'bad', W06: Number.NaN })), {
    minLrFrame: OOV_RULE.min_lr_frame, enrollAlarmDistance: OOV_RULE.enroll_alarm_distance, lrFrame: { W04: -1.3 },
  });
});

test('세기: 거르기 점수와 쓸 수 있는 등록 거리가 모두 있을 때만 약해질 수 있다', () => {
  const far = match('W05', 0.42, 'W05');
  const low = oovOf({ W05: -1.1, W04: -1.3 });
  const cases = [
    ['원본 서버(oov 없음)', result({ top: 'W05', runner: 'W04', enroll: far }), 'strong'],
    ['등록 없음', result({ top: 'W05', runner: 'W04', oov: low }), 'strong'],
    ['등록이 미완성', result({ top: 'W05', runner: 'W04', oov: low, enroll: { ...far, status: 'incomplete' } }), 'strong'],
    ['등록 거리가 숫자가 아님', result({ top: 'W05', runner: 'W04', oov: low, enroll: { ...far, distance: null } }), 'strong'],
    ['2등 긴급 점수가 기준보다 낮음', result({ top: 'W05', runner: 'W04', oov: low, enroll: far }), 'weak'],
    ['2등 긴급 점수가 기준 이상', result({ top: 'W05', runner: 'W04', oov: oovOf({ W05: -1.1, W04: -0.5 }), enroll: far }), 'strong'],
    ['2등 긴급 점수가 기준과 같음', result({ top: 'W05', runner: 'W04', oov: oovOf({ W04: OOV_RULE.min_lr_frame }), enroll: far }), 'strong'],
    ['긴급 후보 점수를 모름', result({ top: 'W05', runner: 'W04', oov: oovOf({ W05: -1.1 }), enroll: far }), 'strong'],
    ['1등 긴급 점수가 낮음', result({ top: 'W10', runner: 'W18', oov: oovOf({ W10: -0.9, W18: -1.0 }), enroll: match('W18', 0.4, 'W10') }), 'weak'],
    ['1·2등 모두 긴급, 하나만 기준 이상', result({ top: 'W03', runner: 'W10', oov: oovOf({ W03: -0.9, W10: -0.6 }), enroll: far }), 'strong'],
    ['등록 1등이 긴급이고 거리 0.321', result({ top: 'W02', runner: 'W16', oov: oovOf({ W02: -1.43, W16: -1.7 }), enroll: match('W02', 0.321, 'W02') }), 'strong'],
    ['등록 1등이 긴급이고 거리가 기준과 같음', result({ top: 'W10', runner: 'W14', oov: oovOf({ W10: -1.0 }), enroll: match('W04', 0.34, 'W10') }), 'strong'],
    ['등록 1등이 긴급이지만 거리 0.35', result({ top: 'W10', runner: 'W14', oov: oovOf({ W10: -1.0 }), enroll: match('W04', 0.35, 'W10') }), 'weak'],
    ['등록 1등이 긴급이고 D 안(등록 때문에만 알림)', result({ top: 'W11', runner: 'W13', oov: oovOf({ W11: -1, W13: -1 }), enroll: match('W10', 0.2, 'W11') }), 'strong'],
  ];
  for (const [name, results, strength] of cases) {
    const d = decide(results);
    assert.equal(d.outcome, 'emergency_possible', name);
    assert.equal(d.strength, strength, name);
  }
});

test('세기: 등록으로 고른 긴급은 강, 등록으로 고른 일반 + 글자 2등 긴급은 점수에 따라', () => {
  const chosenEmergency = decide(result({ top: 'W03', runner: 'W05', oov: oovOf({ W03: -1.5, W05: -1.6 }), enroll: match('W03', 0.2, 'W03') }));
  assert.deepEqual([chosenEmergency.outcome, chosenEmergency.via, chosenEmergency.strength], ['emergency_possible', 'enroll', 'strong']);
  const low = decide(result({ top: 'W08', runner: 'W03', oov: oovOf({ W08: -0.2, W03: -0.9 }), enroll: match('W08', 0.2, 'W08') }));
  assert.deepEqual([low.outcome, low.via, low.chosenId, low.strength], ['emergency_possible', 'enroll', 'W08', 'weak']);
  const high = decide(result({ top: 'W08', runner: 'W03', oov: oovOf({ W08: -0.2, W03: -0.4 }), enroll: match('W08', 0.2, 'W08') }));
  assert.equal(high.strength, 'strong');
});

test('세기는 긴급 가능성에만 붙고, 내 목록 결과에는 약함을 쓰지 않는다', () => {
  const far = match('W05', 0.42, 'W05');
  const low = oovOf({ W05: -1.1, W04: -1.3, W11: -1, W13: -1 });
  assert.equal(decide(result({ top: 'W02', runner: 'W04', accepted: true, margin: 1.2, score: -1, oov: low, enroll: far })).strength, null);
  assert.equal(decide(result({ top: 'W05', runner: 'W06', accepted: true, margin: 1.2, score: -1, oov: low, enroll: far })).strength, null);
  assert.equal(decide(result({ top: 'W11', runner: 'W13', oov: low, enroll: match('W11', 0.4, 'W11') })).strength, null, '못 고름 일반');
  // 내 목록: 기준을 재지 않았으므로 서버가 oov를 보내도 세기를 나누지 않는다.
  const custom = { ...INDEX, customList: { id: 'my-list', title: '내 목록', sha256: 'a'.repeat(64) } };
  const results = result({ top: 'W05', runner: 'W04', oov: low, enroll: far });
  results[0].phrase.list = { id: 'my-list', sha256: 'a'.repeat(64) };
  const d = decide(results, custom);
  assert.deepEqual([d.outcome, d.strength], ['emergency_possible', 'strong']);
  // possibleStrength 자체도 틀린 입력에는 강으로 답한다.
  assert.equal(possibleStrength({}), 'strong');
  assert.equal(possibleStrength({ command: null, runnerUp: null, enroll: null, oov: null }), 'strong');
});

test('고정 사례 전부: oov를 붙여도 판정(outcome·고른 명령·경로)은 바뀌지 않는다', () => {
  let possible = 0;
  let weak = 0;
  for (const c of FIXTURE.cases) {
    const before = decideWard(classifyWardResults(c.results, INDEX));
    for (const value of [-5, 0]) {
      const results = JSON.parse(JSON.stringify(c.results));
      const lr = Object.fromEntries(commands.fixed.map((cmd) => [cmd.id, value]));
      for (const item of results) if (item.phrase && typeof item.phrase === 'object') item.phrase.oov = oovOf(lr);
      const after = decideWard(classifyWardResults(results, INDEX));
      const { strength: s0, ...restBefore } = before;
      const { strength: s1, ...restAfter } = after;
      assert.deepEqual(restAfter, restBefore, `${c.name} (lr ${value})`);
      assert.equal(s1 === null, after.outcome !== 'emergency_possible', c.name);
      if (value === 0 && after.outcome === 'emergency_possible') assert.equal(s1, 'strong', `${c.name}: 점수가 높으면 강`);
      if (after.outcome === 'emergency_possible') possible += 1;
      if (s1 === 'weak') weak += 1;
      assert.ok(s0 === null || s0 === 'strong', `${c.name}: oov가 없으면 약해지지 않는다`);
    }
  }
  assert.ok(possible > 0 && weak > 0, '사례 안에 강·약이 모두 나온다');
});

test('카드: 약할 때만 strength가 붙고, 환자 화면은 강·약이 같다', () => {
  const far = match('W05', 0.42, 'W05');
  const weak = run(result({ top: 'W05', runner: 'W04', oov: oovOf({ W05: -1.1, W04: -1.3 }), enroll: far }));
  const strong = run(result({ top: 'W05', runner: 'W04', oov: oovOf({ W05: -1.1, W04: -0.3 }), enroll: far }));
  const plain = run(result({ top: 'W05', runner: 'W04' }));
  assert.equal(weak.sent.length, 1);
  assert.equal(weak.sent[0].kind, 'emergency_possible');
  assert.equal(weak.sent[0].strength, 'weak');
  for (const r of [strong, plain]) {
    assert.equal(r.sent[0].kind, 'emergency_possible');
    assert.equal('strength' in r.sent[0], false, '강한 카드는 예전 카드 모양 그대로다');
  }
  assert.deepEqual(weak.sent[0].candidates, strong.sent[0].candidates);
  const pick = (v) => ({ tone: v.tone, label: v.label, headline: v.headline, candidates: v.candidates });
  assert.deepEqual(pick(wardView(weak.state, T0)), pick(wardView(strong.state, T0)), '환자 화면 문구·색은 같다');
});

test('간호사 화면: 약한 카드는 경보로 치지 않고, 강한 긴급 가능성 아래·일반 요청 위에 온다', () => {
  const base = { rev: 1, room: '305', text: '긴급 가능성, 확인 필요', candidates: [{ id: 'W05', text: '물', emergency: false }], createdAt: T0, updatedAt: T0 };
  const weakCard = { ...base, id: 'weak-1', kind: 'emergency_possible', strength: 'weak' };
  const strongCard = { ...base, id: 'strong-1', kind: 'emergency_possible' };
  assert.equal(isWeakPossible(weakCard), true);
  assert.equal(isWeakPossible(strongCard), false);
  assert.equal(isWeakPossible({ ...base, id: 'x', kind: 'request', strength: 'weak' }), false, '긴급 가능성 카드에만 해당');
  assert.equal(isAlarmCard(weakCard), false);
  assert.equal(isAlarmCard(strongCard), true);
  assert.equal(isAlarmCard({ ...base, id: 'e', kind: 'emergency', strength: 'weak' }), true, '빨간 카드는 늘 경보');

  const a = upsertNurseCard([], weakCard, T0);
  assert.deepEqual([a.alert, a.alarm], ['new', false], '도착음은 일반 소리');
  assert.equal(hasOpenAlarm(a.cards), false, '반복음 없음');
  const b = upsertNurseCard(a.cards, strongCard, T0 + 10);
  assert.deepEqual([b.alert, b.alarm], ['new', true]);
  assert.equal(hasOpenAlarm(b.cards), true);
  const c = upsertNurseCard(b.cards, { ...base, id: 'req-1', kind: 'request', commandId: 'W05', text: '물을 마시고 싶어요', candidates: [] }, T0 + 20);
  assert.deepEqual(visibleNurseCards(c.cards, 'open').map((x) => x.id), ['strong-1', 'weak-1', 'req-1']);
  assert.deepEqual(nurseSummary(c.cards), { total: 3, open: 3, acked: 0, alarms: 1, weak: 1 });
  assert.equal(nurseTitle(nurseSummary(a.cards), { flash: true }).includes('경보'), false, '약한 카드만 있으면 탭이 깜빡이지 않는다');

  assert.equal(cardLabel(weakCard), '[긴급 가능성 · 약함]');
  assert.equal(cardLabel(strongCard), '[긴급 가능성]');
  assert.equal(cardHeadline(weakCard), '확인 필요');
  assert.equal(cardStrengthNote(weakCard), WEAK_POSSIBLE_NOTE);
  assert.equal(cardStrengthNote(strongCard), null);
  assert.equal(cardStrengthNote({ ...weakCard, selectedId: 'W05' }), null);
  const note = notificationFor(a.cards[0], { label: cardLabel(weakCard), headline: cardHeadline(weakCard) });
  assert.equal(note.urgent, false);
  assert.equal(note.title.includes('🔴'), false);
  assert.equal(notificationFor(strongCard, { label: cardLabel(strongCard), headline: '확인 필요' }).urgent, true);

  // 새로 고침 뒤에도 약함 표시가 남고, 같은 카드의 갱신이 와도 약함이 강으로 바뀌지 않는다(세기는 만들 때 정한다).
  const restored = restoreNurseCards(serializeNurseCards(a.cards));
  assert.equal(restored[0].strength, 'weak');
  const updated = upsertNurseCard(a.cards, { ...weakCard, rev: 2, note: '고르지 않음' }, T0 + 30);
  assert.deepEqual([updated.alert, updated.alarm, updated.cards[0].strength], ['updated', false, 'weak']);
});

test('연습 장면 "못 고름 · 2등 긴급(약함)"은 약한 카드를, 예전 장면은 강한 카드를 보낸다', () => {
  const weakResults = practiceResults('uncertain_emergency_weak', INDEX);
  assert.deepEqual(weakResults[0].phrase.oov.rule, { ...PRACTICE_OOV_RULE });
  assert.equal(run(weakResults).sent[0].strength, 'weak');
  const strong = run(practiceResults('uncertain_emergency', INDEX)).sent[0];
  assert.equal(strong.kind, 'emergency_possible');
  assert.equal('strength' in strong, false);
});
