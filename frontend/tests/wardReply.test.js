// wardReply.test.js — 간호사 답장(간호사 창 → 환자 창) 검사 (node --test).
// 답장 문장 고르기, 채널 메시지 검사, 간호사 카드 처리(답장 = 확인), 환자 쪽 상태도(답장 띠·음성 읽기)를 본다.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { makeMessage, parseMessage } from '../src/ward/wardChannel.js';
import { buildCommandIndex } from '../src/ward/wardCommands.js';
import { ACK_NOTICE_MS, WARD_TEXT, createWardState, stepWard, wardView } from '../src/ward/wardMachine.js';
import { practiceResults } from '../src/ward/wardPractice.js';
import {
  NURSE_REPLIES, NURSE_REPLY_IDS, REPLY_NOTICE_MS, replyById, replyNoticeText, replyOptionsFor, replySpeakText,
} from '../src/ward/wardReply.js';
import {
  ackNurseCard, cardReplyNote, hasOpenAlarm, replyNurseCard, restoreNurseCards, serializeNurseCards, upsertNurseCard,
} from '../src/ward/wardStore.js';

const commands = JSON.parse(readFileSync(new URL('../src/ward/commands.json', import.meta.url), 'utf8'));
const INDEX = buildCommandIndex(commands);
const T0 = 4_000_000;

/** 간호사 창이 받는 카드. */
const card = (over = {}) => ({
  id: 'w-1', rev: 1, room: '305', kind: 'request', commandId: 'W05', text: '물을 마시고 싶어요', candidates: [],
  createdAt: T0, updatedAt: T0, ...over,
});

/** 상태도를 여러 단계 돌린다. */
function run(state, events) {
  let s = state;
  const effects = [];
  for (const e of events) {
    const r = stepWard(s, e);
    s = r.state;
    effects.push(...r.effects);
  }
  return { state: s, effects };
}

/** 일반 요청(물)을 보내 '보냈어요' 화면까지 간 상태와 보낸 카드. */
function sentRequest() {
  const start = createWardState({ index: INDEX, sessionKey: 'r' });
  const a = run(start, [{ type: 'SIMULATE', at: T0, results: practiceResults('accepted_normal', INDEX, { commandId: 'W05' }) }]);
  assert.equal(a.state.phase, 'confirm');
  const b = run(a.state, [{ type: 'TICK', at: a.state.confirm.endsAt + 1 }]);
  const sent = [...a.effects, ...b.effects].filter((e) => e.type === 'SEND_CARD').map((e) => e.card);
  assert.equal(sent.length, 1);
  return { state: b.state, card: sent[0], at: a.state.confirm.endsAt + 1 };
}

test('답장 문장: 세 가지, 카드 종류에 따라 보이는 버튼이 다르다', () => {
  assert.deepEqual(NURSE_REPLY_IDS, ['coming', 'wait5', 'again']);
  assert.equal(replyById('coming').label, '곧 갈게요');
  assert.equal(replyById('nope'), null);
  const ids = (c) => replyOptionsFor(c).map((r) => r.id);
  assert.deepEqual(ids(card()), ['coming', 'wait5', 'again'], '일반 요청');
  assert.deepEqual(ids(card({ kind: 'check' })), ['coming', 'wait5', 'again'], '확인 필요');
  assert.deepEqual(ids(card({ kind: 'emergency' })), ['coming'], '긴급에는 기다리라는 답·다시 말해 달라는 답을 보이지 않는다');
  assert.deepEqual(ids(card({ kind: 'emergency_call' })), ['coming', 'again'], '긴급 호출(내용 미확인)');
  assert.deepEqual(ids(card({ kind: 'emergency_possible' })), ['coming', 'again']);
  assert.deepEqual(ids(card({ kind: 'emergency_possible', strength: 'weak' })), ['coming', 'again']);
  assert.deepEqual(ids(card({ reply: { id: 'coming', at: T0 } })), [], '이미 답장한 카드');
  assert.deepEqual(ids(card({ cancelRequested: true })), [], '환자가 취소를 요청한 카드');
  assert.deepEqual(ids(null), []);
  for (const r of NURSE_REPLIES) {
    assert.ok(r.patient.length > 0 && r.label.length > 0);
    assert.ok(replySpeakText(r.id).includes('간호사'));
  }
  assert.equal(replyNoticeText('coming', '물을 마시고 싶어요'), '간호사: 곧 갈게요 (‘물을 마시고 싶어요’)');
  assert.equal(replyNoticeText('again'), '간호사: 다시 한 번 말해 주세요');
  assert.equal(replyNoticeText('nope', 'x'), '');
  assert.equal(replySpeakText('nope'), '');
});

test('채널: CARD_REPLY는 간호사 창이 보낸, 아는 답장 ID와 카드 ID가 있는 메시지만 받는다', () => {
  const ok = (body, from = 'nurse') => parseMessage(makeMessage('CARD_REPLY', body, { from, at: T0 }));
  assert.equal(ok({ cardIds: ['w-1', 'w-2'], room: '305', replyId: 'coming' }).replyId, 'coming');
  assert.equal(ok({ cardIds: ['w-1'], room: '305', replyId: 'free text' }), null, '모르는 답장');
  assert.equal(ok({ cardIds: [], room: '305', replyId: 'coming' }), null);
  assert.equal(ok({ cardIds: [3], room: '305', replyId: 'coming' }), null);
  assert.equal(ok({ cardIds: ['w-1'], room: '305', replyId: 'coming' }, 'ward'), null, '환자 창이 보낸 답장은 없다');
});

test('간호사 카드: 답장하면 확인으로도 처리하고, 한 카드에 한 번만 답장한다', () => {
  const a = upsertNurseCard([], card({ kind: 'emergency', commandId: 'W02', text: '숨쉬기가 힘들어요' }), T0);
  assert.equal(hasOpenAlarm(a.cards), true);
  const r = replyNurseCard(a.cards, 'w-1', 'coming', T0 + 5000);
  assert.deepEqual([r.cardIds, r.room, r.replyId], [['w-1'], '305', 'coming']);
  assert.equal(r.cards[0].acked, true);
  assert.equal(r.cards[0].ackedAt, T0 + 5000);
  assert.deepEqual(r.cards[0].reply, { id: 'coming', at: T0 + 5000 });
  assert.equal(hasOpenAlarm(r.cards), false, '답장하면 반복음이 멈춘다');
  assert.match(cardReplyNote(r.cards[0]), /^답장: 곧 갈게요 · \d\d:\d\d$/);
  assert.equal(cardReplyNote(a.cards[0]), null);
  // 두 번째 답장·모르는 답장·없는 카드는 아무것도 바꾸지 않는다.
  const again = replyNurseCard(r.cards, 'w-1', 'again', T0 + 6000);
  assert.deepEqual([again.cardIds, again.cards], [[], r.cards]);
  assert.deepEqual(replyNurseCard(a.cards, 'w-1', 'nope', T0).cardIds, []);
  assert.deepEqual(replyNurseCard(a.cards, 'zz', 'coming', T0).cardIds, []);
  assert.deepEqual(replyNurseCard(null, 'w-1', 'coming', T0), { cards: [], cardIds: [], room: null, replyId: null });
  // 새로 고침 뒤에도 답장 표시가 남는다.
  assert.deepEqual(restoreNurseCards(serializeNurseCards(r.cards))[0].reply, { id: 'coming', at: T0 + 5000 });
});

test('간호사 카드: 먼저 확인한 카드에도 답장할 수 있고, 합친 카드는 원래 ID를 모두 보낸다', () => {
  const a = upsertNurseCard([], card(), T0);
  const b = upsertNurseCard(a.cards, card({ id: 'w-2' }), T0 + 1000);
  assert.equal(b.alert, 'merged');
  const acked = ackNurseCard(b.cards, b.cardId, T0 + 2000);
  const r = replyNurseCard(acked.cards, b.cardId, 'wait5', T0 + 9000);
  assert.deepEqual(r.cardIds, ['w-1', 'w-2']);
  assert.equal(r.cards[0].ackedAt, T0 + 2000, '이미 확인한 시각은 그대로 둔다');
  assert.equal(r.cards[0].reply.id, 'wait5');
});

test('간호사 카드: 답장한 뒤 환자가 카드를 바꾸면(취소 요청 등) 다시 확인 대기가 되고 답장 표시는 지운다', () => {
  const a = upsertNurseCard([], card(), T0);
  const r = replyNurseCard(a.cards, 'w-1', 'wait5', T0 + 1000);
  const u = upsertNurseCard(r.cards, card({ rev: 2, cancelRequested: true }), T0 + 2000);
  assert.equal(u.alert, 'updated');
  assert.equal(u.cards[0].acked, false);
  assert.equal(u.cards[0].reply, null);
  assert.deepEqual(replyOptionsFor(u.cards[0]), [], '취소 요청 카드에는 답장 버튼이 없다');
});

test('환자 화면: 답장을 받으면 카드가 확인되고, 답장 띠가 뜨고, 읽어 줄 문장을 낸다', () => {
  const { state, card: sent, at } = sentRequest();
  assert.equal(wardView(state, at).reply, null);
  const r = run(state, [{ type: 'NURSE_REPLY', at: at + 1000, cardIds: [sent.id], room: sent.room, replyId: 'wait5' }]);
  const kept = r.state.cards[sent.id];
  assert.equal(kept.acked, true);
  assert.deepEqual(kept.reply, { id: 'wait5', at: at + 1000 });
  const view = wardView(r.state, at + 1000);
  assert.deepEqual(view.reply, { id: 'wait5', text: `간호사: 5분 안에 갈게요 · 조금만 기다려 주세요 (‘${sent.text}’)` });
  assert.equal(view.acked, false, '답장 띠가 확인 띠를 대신한다');
  assert.equal(view.sub, WARD_TEXT.acked, '결과 칸의 작은 글씨는 확인으로 바뀐다');
  assert.deepEqual(r.effects.filter((e) => e.type === 'SPEAK').map((e) => e.text), [replySpeakText('wait5')]);
  // 띠는 REPLY_NOTICE_MS 동안 보인다(확인 띠보다 길다).
  assert.ok(REPLY_NOTICE_MS > ACK_NOTICE_MS);
  assert.notEqual(wardView(r.state, at + REPLY_NOTICE_MS).reply, null);
  assert.equal(wardView(r.state, at + 1000 + REPLY_NOTICE_MS).reply, null);
  const later = run(r.state, [{ type: 'TICK', at: at + 1000 + REPLY_NOTICE_MS }]);
  assert.equal(later.state.replyNotice, null);
  assert.equal(later.state.cards[sent.id].reply.id, 'wait5', '카드에는 답장 기록이 남는다');
});

test('환자 화면: 긴급 카드 답장, 모르는 답장, 모르는 카드', () => {
  const start = createWardState({ index: INDEX, sessionKey: 'e' });
  const em = run(start, [{ type: 'SIMULATE', at: T0, results: practiceResults('accepted_emergency', INDEX) }]);
  const sent = em.effects.find((e) => e.type === 'SEND_CARD').card;
  assert.equal(sent.kind, 'emergency');
  assert.notEqual(wardView(em.state, T0).alarm, null, '확인 전에는 긴급 띠가 있다');
  const replied = run(em.state, [{ type: 'NURSE_REPLY', at: T0 + 2000, cardIds: [sent.id], room: sent.room, replyId: 'coming' }]);
  const view = wardView(replied.state, T0 + 2000);
  assert.equal(view.alarm, null, '답장은 확인이기도 하므로 긴급 대기 띠가 내려간다');
  assert.equal(view.reply.text, `간호사: 곧 갈게요 (‘${sent.text}’)`);

  // 모르는 답장 ID(다른 판의 간호사 창): 확인으로만 처리하고 답장 띠·읽기는 없다.
  const odd = run(em.state, [{ type: 'NURSE_REPLY', at: T0 + 2000, cardIds: [sent.id], room: sent.room, replyId: 'nope' }]);
  assert.equal(odd.state.cards[sent.id].acked, true);
  assert.equal(wardView(odd.state, T0 + 2000).reply, null);
  assert.equal(wardView(odd.state, T0 + 2000).acked, true);
  assert.deepEqual(odd.effects.filter((e) => e.type === 'SPEAK'), []);

  // 환자 창을 새로 연 뒤 온 답장(카드를 모름): 같은 병실이면 요청 이름 없이 보이고, 다른 병실이면 무시한다.
  const fresh = createWardState({ index: INDEX, sessionKey: 'f' });
  const same = run(fresh, [{ type: 'NURSE_REPLY', at: T0, cardIds: ['gone-1'], room: fresh.settings.room, replyId: 'again' }]);
  assert.deepEqual(wardView(same.state, T0).reply, { id: 'again', text: '간호사: 다시 한 번 말해 주세요' });
  const other = run(fresh, [{ type: 'NURSE_REPLY', at: T0, cardIds: ['gone-1'], room: 'other-room', replyId: 'again' }]);
  assert.equal(wardView(other.state, T0).reply, null);
  assert.deepEqual(other.effects, []);
});

test('환자 화면: 긴급 가능성 카드 답장에는 요청 문장을 붙이지 않는다(문장이 정해지지 않았다)', () => {
  const start = createWardState({ index: INDEX, sessionKey: 'p' });
  const p = run(start, [{ type: 'SIMULATE', at: T0, results: practiceResults('uncertain_emergency', INDEX) }]);
  const sent = p.effects.find((e) => e.type === 'SEND_CARD').card;
  assert.equal(sent.kind, 'emergency_possible');
  const r = run(p.state, [{ type: 'NURSE_REPLY', at: T0 + 500, cardIds: [sent.id], room: sent.room, replyId: 'again' }]);
  assert.equal(wardView(r.state, T0 + 500).reply.text, '간호사: 다시 한 번 말해 주세요');
});
