// wardRelay.test.js — 병실 화면 중계(두 번째 통로) 검사 (node --test).
// 가짜 WebSocket으로 본다: 서버 안내 읽기, 주소 만들기, 다시 연결, 두 통로로 온 같은 메시지를 한 번만 처리하기,
// 다른 간호사 기기의 확인·답장 반영. 실제 서버와의 연결은 server/tests(파이썬)와 브라우저 확인에서 본다.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { makeMessage, openWardChannel } from '../src/ward/wardChannel.js';
import {
  RELAY_CODE_PARAM, RELAY_INFO_PATH, RELAY_MAX_FIRST_FAILURES, RELAY_RETRY_MAX_MS, RELAY_RETRY_MIN_MS, openRelay, probeRelay, relayInfoBase,
  readRelayCode, relayNotice, relayUrl,
} from '../src/ward/wardRelay.js';
import { applyPeerMessage, upsertNurseCard } from '../src/ward/wardStore.js';

/** 가짜 WebSocket: 만든 것을 sockets에 모으고, 시험이 open/message/close를 직접 일으킨다. */
function fakeSockets() {
  const sockets = [];
  class FakeSocket {
    constructor(url) {
      this.url = url;
      this.sent = [];
      this.closed = false;
      sockets.push(this);
    }

    send(text) { this.sent.push(JSON.parse(text)); }

    close() { this.closed = true; }

    open() { this.onopen?.(); }

    receive(data) { this.onmessage?.({ data: typeof data === 'string' ? data : JSON.stringify(data) }); }

    drop() { this.onclose?.(); }
  }
  return { sockets, FakeSocket };
}

/** 가짜 타이머: 걸린 일을 모아 두고 시험이 직접 실행한다. */
function fakeTimers() {
  const pending = [];
  return {
    pending,
    setTimer: (fn, ms) => { const t = { fn, ms }; pending.push(t); return t; },
    clearTimer: (t) => { const i = pending.indexOf(t); if (i >= 0) pending.splice(i, 1); },
    runNext() { const t = pending.shift(); t.fn(); return t.ms; },
  };
}

/** 가짜 BroadcastChannel 한 쌍 (같은 브라우저의 두 창). */
function fakeBroadcast() {
  const listeners = new Set();
  const make = () => {
    let mine = null;
    return {
      addEventListener: (_t, fn) => { mine = fn; listeners.add(fn); },
      removeEventListener: (_t, fn) => listeners.delete(fn),
      postMessage: (data) => { for (const fn of [...listeners]) if (fn !== mine) fn({ data: structuredClone(data) }); },
      close() {},
    };
  };
  return make;
}

const card = (over = {}) => ({
  id: 'w-1', rev: 1, room: '305', kind: 'request', commandId: 'W05', text: '물을 마시고 싶어요', candidates: [],
  createdAt: 1, updatedAt: 1, ...over,
});

test('probeRelay: 중계 서버의 안내만 받아들인다 (원본 서버·꺼진 서버·다른 응답은 중계 없음)', async () => {
  const ok = { relay: true, version: 1, ws_path: '/ws/ward-relay', port: 8000, lan: true, code_required: false,
    nurse_urls: ['http://192.168.0.10:8000/?relay_code=123456#nurse', 5] };
  const fetchOf = (res) => async (url, init) => {
    assert.equal(url, RELAY_INFO_PATH);
    assert.equal(init.cache, 'no-store');
    return res;
  };
  assert.deepEqual(await probeRelay(fetchOf({ ok: true, json: async () => ok })), {
    wsPath: '/ws/ward-relay', port: 8000, lan: true, tunnel: false, codeRequired: false, sameOrigin: false,
    nurseUrls: ['http://192.168.0.10:8000/?relay_code=123456#nurse'], nursePath: null,
  });
  const viaTunnel = await probeRelay(fetchOf({ ok: true, json: async () => ({ relay: true, ws_path: '/ws/ward-relay', port: 8000,
    lan: false, tunnel: true, code_required: true, same_origin: true }) }));
  assert.deepEqual([viaTunnel.tunnel, viaTunnel.codeRequired, viaTunnel.sameOrigin, viaTunnel.nurseUrls, viaTunnel.nursePath],
    [true, true, true, [], null]);
  const local = await probeRelay(fetchOf({ ok: true, json: async () => ({ ...ok, tunnel: true, nurse_path: '/?relay_code=abc123#nurse' }) }));
  assert.equal(local.nursePath, '/?relay_code=abc123#nurse');
  assert.equal(await probeRelay(fetchOf({ ok: false, json: async () => ok })), null, '404');
  assert.equal(await probeRelay(fetchOf({ ok: true, json: async () => { throw new Error('html'); } })), null, 'JSON이 아님(화면 파일이 옴)');
  assert.equal(await probeRelay(fetchOf({ ok: true, json: async () => ({ ...ok, relay: false }) })), null);
  assert.equal(await probeRelay(fetchOf({ ok: true, json: async () => ({ ...ok, port: 'x' }) })), null);
  assert.equal(await probeRelay(fetchOf({ ok: true, json: async () => ({ ...ok, ws_path: 'ws://evil' }) })), null);
  assert.equal(await probeRelay(async () => { throw new Error('서버 꺼짐'); }), null);
  assert.equal(await probeRelay(null), null);
});

test('주소: 화면을 연 호스트의 중계 포트로, 접속 코드는 주소창에서', () => {
  const info = { wsPath: '/ws/ward-relay', port: 8000 };
  assert.equal(relayUrl(info, { protocol: 'http:', hostname: '127.0.0.1' }, 'ward'), 'ws://127.0.0.1:8000/ws/ward-relay?role=ward');
  assert.equal(relayUrl(info, { protocol: 'http:', hostname: 'localhost' }, 'nurse'), 'ws://127.0.0.1:8000/ws/ward-relay?role=nurse');
  assert.equal(relayUrl(info, { protocol: 'http:', hostname: '192.168.0.10' }, 'nurse', '123456'),
    'ws://192.168.0.10:8000/ws/ward-relay?role=nurse&code=123456');
  assert.equal(relayUrl(info, { protocol: 'https:', hostname: 'ward.example' }, 'nurse'), 'wss://ward.example:8000/ws/ward-relay?role=nurse');
  // 다른 기기의 화면: 화면을 받은 주소 그대로 붙는다 (터널 주소는 포트 없이 wss, 같은 와이파이 주소는 그 포트 그대로).
  const remote = { ...info, sameOrigin: true };
  assert.equal(relayUrl(remote, { protocol: 'https:', hostname: 'calm-river-12.trycloudflare.com', host: 'calm-river-12.trycloudflare.com' },
    'nurse', 'abcdef0123456789abcdef01'), 'wss://calm-river-12.trycloudflare.com/ws/ward-relay?role=nurse&code=abcdef0123456789abcdef01');
  assert.equal(relayUrl(remote, { protocol: 'http:', hostname: '192.168.0.10', host: '192.168.0.10:8000' }, 'nurse', '123456'),
    'ws://192.168.0.10:8000/ws/ward-relay?role=nurse&code=123456');
  assert.equal(relayUrl(remote, { protocol: 'https:', hostname: 'x.example', host: '' }, 'nurse'), null);
  assert.equal(readRelayCode({ search: `?${RELAY_CODE_PARAM}=abcdef0123456789abcdef01` }), 'abcdef0123456789abcdef01', '터널용 긴 코드');
  assert.equal(relayUrl(info, { protocol: 'http:', hostname: '127.0.0.1' }, 'doctor'), null);
  assert.equal(relayUrl(null, { protocol: 'http:', hostname: '127.0.0.1' }, 'ward'), null);
  assert.equal(relayUrl(info, { protocol: 'http:', hostname: '' }, 'ward'), null);
  assert.equal(readRelayCode({ search: `?${RELAY_CODE_PARAM}=123456` }), '123456');
  assert.equal(readRelayCode({ search: `?practice=1&${RELAY_CODE_PARAM}=abc123` }), 'abc123');
  assert.equal(readRelayCode({ search: `?${RELAY_CODE_PARAM}=1` }), null, '너무 짧음');
  assert.equal(readRelayCode({ search: `?${RELAY_CODE_PARAM}=12%2634` }), null, '숫자·영문만');
  assert.equal(readRelayCode({ search: '' }), null);
  assert.equal(readRelayCode(null), null);
});

test('openRelay: 연결·연결 수 알림·메시지, 끊기면 간격을 늘려 가며 다시 붙는다', () => {
  const { sockets, FakeSocket } = fakeSockets();
  const timers = fakeTimers();
  const got = [];
  const events = [];
  const relay = openRelay({
    url: 'ws://x', onMessage: (m) => got.push(m), onStatus: (s, e) => events.push([e, s.state, s.ward, s.nurse]),
    WebSocketImpl: FakeSocket, ...timers,
  });
  assert.equal(relay.status().state, 'connecting');
  assert.equal(relay.send({ a: 1 }), false, '연결 전에는 보내지 않는다');
  sockets[0].open();
  sockets[0].receive({ relay: 'presence', version: 1, ward: 1, nurse: 2 });
  sockets[0].receive({ app: 'silent-talk-ward', type: 'HELLO' });
  sockets[0].receive('not json');
  sockets[0].receive({ relay: 'something-new' });
  assert.deepEqual(events, [['open', 'open', null, null], ['presence', 'open', 1, 2]]);
  assert.deepEqual(got, [{ app: 'silent-talk-ward', type: 'HELLO' }], '서버 알림과 깨진 글자는 화면 메시지로 넘기지 않는다');
  assert.equal(relay.send({ a: 1 }), true);
  assert.deepEqual(sockets[0].sent, [{ a: 1 }]);

  sockets[0].drop();
  assert.deepEqual(events.at(-1), ['close', 'closed', null, null]);
  assert.equal(relay.send({ a: 2 }), false);
  assert.equal(timers.runNext(), RELAY_RETRY_MIN_MS);
  sockets[1].drop(); // 서버가 아직 꺼져 있음
  assert.equal(timers.runNext(), RELAY_RETRY_MIN_MS * 2);
  for (let i = 0; i < 6; i += 1) { sockets.at(-1).drop(); timers.runNext(); }
  assert.equal(timers.pending.length, 0);
  sockets.at(-1).drop();
  assert.equal(timers.pending[0].ms, RELAY_RETRY_MAX_MS, '간격은 최대값에서 멈춘다');
  assert.equal(relay.status().state, 'closed', '한 번 연결된 적이 있으면 포기하지 않는다');
  timers.runNext();
  sockets.at(-1).open();
  assert.deepEqual(events.at(-1), ['open', 'open', null, null]);
  sockets.at(-1).drop();
  assert.equal(timers.pending[0].ms, RELAY_RETRY_MIN_MS, '다시 연결되면 간격을 처음으로 돌린다');

  relay.close();
  assert.equal(timers.pending.length, 0, '닫으면 다시 붙지 않는다');
  const before = sockets.length;
  sockets.at(-1).drop();
  assert.equal(sockets.length, before);
});

test('openRelay: 한 번도 연결하지 못하면(주소·접속 코드가 틀림) 몇 번 뒤 그만 시도한다', () => {
  const { sockets, FakeSocket } = fakeSockets();
  const timers = fakeTimers();
  const events = [];
  const relay = openRelay({ url: 'ws://x', onMessage() {}, onStatus: (s, e) => events.push([e, s.state]), WebSocketImpl: FakeSocket, ...timers });
  for (let i = 0; i < RELAY_MAX_FIRST_FAILURES - 1; i += 1) {
    sockets.at(-1).drop();
    assert.equal(relay.status().state, 'connecting');
    timers.runNext();
  }
  sockets.at(-1).drop();
  assert.deepEqual(events, [['failed', 'failed']]);
  assert.equal(timers.pending.length, 0);
  assert.equal(sockets.length, RELAY_MAX_FIRST_FAILURES);
  // WebSocket을 만들 수 없는 브라우저도 같은 길로 끝난다.
  const t2 = fakeTimers();
  const r2 = openRelay({ url: 'ws://x', onMessage() {}, WebSocketImpl: function Broken() { throw new Error('no'); }, ...t2 });
  while (t2.pending.length) t2.runNext();
  assert.equal(r2.status().state, 'failed');
});

test('안내 문구: 중계가 없으면 아무것도 보이지 않고, 끊김·상대 화면 없음은 경고로 보인다', () => {
  assert.equal(relayNotice(null, 'nurse'), null);
  assert.equal(relayNotice({ state: 'off' }, 'nurse'), null);
  assert.equal(relayNotice({ state: 'connecting' }, 'ward'), null);
  assert.deepEqual(relayNotice({ state: 'open', ward: 1, nurse: 2 }, 'nurse'), { text: '다른 기기 연결 켜짐 · 환자 화면 1대 · 간호사 화면 2대', warn: false });
  assert.equal(relayNotice({ state: 'open', ward: 0, nurse: 1 }, 'nurse').warn, true);
  assert.equal(relayNotice({ state: 'open', ward: 1, nurse: 0 }, 'ward').warn, true);
  assert.equal(relayNotice({ state: 'open', ward: 1, nurse: 1 }, 'ward').warn, false);
  assert.equal(relayNotice({ state: 'open', ward: null, nurse: null }, 'nurse').warn, false);
  assert.equal(relayNotice({ state: 'closed' }, 'ward').warn, true);
  assert.equal(relayNotice({ state: 'failed' }, 'nurse').warn, true);
});

test('채널: 두 통로로 함께 보내고, 두 통로로 온 같은 메시지는 한 번만 처리한다', () => {
  const broadcast = fakeBroadcast();
  const { sockets, FakeSocket } = fakeSockets();
  const timers = fakeTimers();
  const wardGot = [];
  const nurseGot = [];
  const ward = openWardChannel((m) => wardGot.push(m), { from: 'ward', factory: broadcast });
  const nurse = openWardChannel((m) => nurseGot.push(m), { from: 'nurse', factory: broadcast });
  assert.equal(ward.relayStatus(), null, '중계를 붙이기 전');
  ward.attachRelay({ url: 'ws://w', WebSocketImpl: FakeSocket, ...timers });
  nurse.attachRelay({ url: 'ws://n', WebSocketImpl: FakeSocket, ...timers });
  const [wardSocket, nurseSocket] = sockets;
  wardSocket.open();
  nurseSocket.open();
  assert.equal(ward.relayStatus().state, 'open');

  assert.equal(ward.post('CARD_UPSERT', { card: card() }), true);
  assert.equal(nurseGot.length, 1, '브라우저 통로로 한 번');
  assert.equal(wardSocket.sent.length, 1, '중계로도 보냈다');
  assert.equal(wardSocket.sent[0].mid, nurseGot[0].mid);
  nurseSocket.receive(wardSocket.sent[0]); // 서버가 같은 메시지를 중계로도 전달
  assert.equal(nurseGot.length, 1, '같은 메시지는 다시 처리하지 않는다');

  // 스위치 누름·답장처럼 두 번 처리되면 안 되는 메시지도 한 번만.
  nurse.post('SWITCH_PRESS', { repeat: false });
  wardSocket.receive(nurseSocket.sent.at(-1));
  nurse.post('CARD_REPLY', { cardIds: ['w-1'], room: '305', replyId: 'coming' });
  wardSocket.receive(nurseSocket.sent.at(-1));
  assert.deepEqual(wardGot.map((m) => m.type), ['SWITCH_PRESS', 'CARD_REPLY']);

  // 내가 보낸 것이 중계에서 되돌아와도 무시한다.
  wardSocket.receive(wardSocket.sent[0]);
  assert.equal(wardGot.length, 2);
  ward.close();
  nurse.close();
  assert.equal(wardSocket.closed && nurseSocket.closed, true, '채널을 닫으면 중계도 닫는다');
});

test('채널: 브라우저 통로가 없어도(다른 기기) 중계만으로 주고받는다', () => {
  const { sockets, FakeSocket } = fakeSockets();
  const timers = fakeTimers();
  const got = [];
  const phone = openWardChannel((m) => got.push(m), { from: 'nurse', factory: () => { throw new Error('no BroadcastChannel'); } });
  assert.equal(phone.available, false);
  assert.equal(phone.post('HELLO', {}), false, '통로가 하나도 없으면 보내지 못한다');
  phone.attachRelay({ url: 'ws://n', WebSocketImpl: FakeSocket, ...timers });
  assert.equal(phone.post('HELLO', {}), false, '연결 전');
  sockets[0].open();
  assert.equal(phone.post('HELLO', {}), true);
  assert.equal(sockets[0].sent.at(-1).type, 'HELLO');
  sockets[0].receive(makeMessage('CARD_UPSERT', { card: card() }, { from: 'ward', at: 1 }));
  sockets[0].receive({ app: 'other', type: 'CARD_UPSERT' });
  sockets[0].receive(makeMessage('CARD_UPSERT', { card: { id: 3 } }, { from: 'ward', at: 1 }));
  assert.equal(got.length, 1, '중계로 온 메시지도 같은 검사를 거친다');
  phone.close();
});

test('채널: 같은 쪽 메시지는 중계로 온 다른 기기의 것만 onPeer로 받고, 같은 브라우저의 것은 무시한다', () => {
  const broadcast = fakeBroadcast();
  const { sockets, FakeSocket } = fakeSockets();
  const timers = fakeTimers();
  const peers = [];
  const got = [];
  const nurse = openWardChannel((m) => got.push(m), { from: 'nurse', factory: broadcast, onPeer: (m) => peers.push(m) });
  const nurse2 = openWardChannel(() => {}, { from: 'nurse', factory: broadcast });
  nurse.attachRelay({ url: 'ws://n', WebSocketImpl: FakeSocket, ...timers });
  sockets[0].open();
  nurse2.post('CARD_ACK', { cardIds: ['w-1'], room: '305' }); // 같은 브라우저의 다른 간호사 창 (카드 저장을 함께 쓰므로 따로 처리하지 않는다)
  assert.equal(peers.length, 0);
  sockets[0].receive(makeMessage('CARD_ACK', { cardIds: ['w-1'], room: '305' }, { from: 'nurse', at: 1 })); // 다른 기기
  assert.deepEqual(peers.map((m) => m.type), ['CARD_ACK']);
  assert.equal(got.length, 0, '상대 쪽 메시지로 넘기지 않는다');
  nurse.close();
  nurse2.close();
});

test('간호사 카드: 다른 기기의 확인·답장을 이 화면의 카드에 반영한다', () => {
  const a = upsertNurseCard([], card(), 100);
  const b = upsertNurseCard(a.cards, card({ id: 'w-2' }), 200); // 같은 요청이 합쳐진 카드 (ids: w-1, w-2)
  const acked = applyPeerMessage(b.cards, { type: 'CARD_ACK', cardIds: ['w-2'] }, 300);
  assert.equal(acked.changed, true);
  assert.equal(acked.cards[0].acked, true);
  assert.equal(applyPeerMessage(acked.cards, { type: 'CARD_ACK', cardIds: ['w-1'] }, 400).changed, false, '이미 확인한 카드');
  const replied = applyPeerMessage(acked.cards, { type: 'CARD_REPLY', cardIds: ['w-1'], replyId: 'coming' }, 500);
  assert.equal(replied.changed, true);
  assert.deepEqual(replied.cards[0].reply, { id: 'coming', at: 500 });
  assert.equal(replied.cards[0].ackedAt, 300);
  assert.deepEqual(applyPeerMessage(b.cards, { type: 'CARD_ACK', cardIds: ['zz'] }, 1), { cards: b.cards, changed: false });
  assert.equal(applyPeerMessage(b.cards, { type: 'HELLO' }, 1).changed, false);
  assert.deepEqual(applyPeerMessage(null, { type: 'CARD_ACK', cardIds: ['w-1'] }, 1), { cards: [], changed: false });
});

test('relayInfoBase: 인식 서버 주소가 전체 주소면 그 주소로, 화면을 준 서버가 인식 서버면 화면과 같은 주소로 묻는다', async () => {
  assert.equal(relayInfoBase('http://localhost:8000'), 'http://localhost:8000');
  assert.equal(relayInfoBase('http://localhost:8000/'), 'http://localhost:8000', '끝의 /는 뗀다');
  assert.equal(relayInfoBase('https://example.test:8443//'), 'https://example.test:8443');
  assert.equal(relayInfoBase('/'), '', '다른 기기가 여는 화면(서버가 준 화면)');
  assert.equal(relayInfoBase(''), '');
  assert.equal(relayInfoBase(undefined), '');
  assert.equal(relayInfoBase('localhost:8000'), '', '전체 주소가 아니면 화면과 같은 주소');
  const asked = [];
  const fetchImpl = async (url) => { asked.push(url); return { ok: false, json: async () => ({}) }; };
  await probeRelay(fetchImpl, relayInfoBase('http://localhost:8000/'));
  await probeRelay(fetchImpl, relayInfoBase('/'));
  assert.deepEqual(asked, [`http://localhost:8000${RELAY_INFO_PATH}`, RELAY_INFO_PATH]);
  for (const page of ['../src/pages/WardPage.jsx', '../src/pages/NursePage.jsx']) {
    assert.match(readFileSync(new URL(page, import.meta.url), 'utf8'),
      /probeRelay\(undefined, relayInfoBase\(apiClient\.defaults\.baseURL\)\)/, page);
  }
});
