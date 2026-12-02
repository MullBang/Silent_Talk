// wardChannel.js — 환자 창(#ward)과 간호사 창(#nurse) 사이 메시지 형식과 BroadcastChannel 래퍼 (node --test로 검사).
// BroadcastChannel은 주소(scheme·host·port)가 같은 창끼리만 통한다. 두 창은 반드시 같은 주소(localhost:5173)로 연다.
//
// 다른 기기(같은 와이파이의 휴대폰 등)와는 중계 서버를 거쳐 통한다(wardRelay.js, attachRelay). 두 통로를 함께 쓰며,
// 같은 메시지가 두 통로로 와도 메시지 번호(mid)로 한 번만 처리한다. 중계 서버가 없으면 지금처럼 같은 브라우저의 창끼리만 통한다.
//
// 메시지 공통: {app:'silent-talk-ward', v:1, type, from:'ward'|'nurse', at(ms), mid(메시지 번호)}
//   CARD_UPSERT  ward→nurse  {card}            카드 새로 보냄·갱신 (card.id와 card.rev로 구분)
//   CARD_ACK     nurse→ward  {cardIds, room}   간호사 [확인] → 환자 화면 "간호사가 확인했어요"
//   CARD_REPLY   nurse→ward  {cardIds, room, replyId}  간호사 답장(미리 정한 문장, wardReply.js) → 환자 화면에 띠로 보이고 확인으로도 처리
//   SWITCH_PRESS nurse→ward  {repeat}          간호사 창에 들어온 스위치(키) 입력을 환자 창으로 넘김
//   ROOM_STATE   ward→nurse  {room, state, phase, windowId}  병실 번호·가상 병실·환자 화면 단계 (windowId: 환자 창 구분)
//                                          바뀔 때마다 + ROOM_HEARTBEAT_MS마다 보낸다. 간호사 창은 ROOM_STALE_MS 동안 소식이 없는 줄을 지운다.
//   ROOM_CLOSED  ward→nurse  {windowId}        환자 창이 닫히거나 새로 고침됨 → 간호사 창이 그 창의 병실 줄을 바로 지움
//   HELLO        nurse→ward  {}                간호사 창이 열림 → 환자 창이 병실 상태와 확인 안 된 카드를 다시 보냄

import { CARD_KINDS } from './wardMachine.js';
import { openRelay } from './wardRelay.js';
import { NURSE_REPLY_IDS } from './wardReply.js';

export const WARD_CHANNEL_NAME = 'silent-talk-ward';
export const WARD_APP_ID = 'silent-talk-ward';
export const WARD_PROTOCOL_VERSION = 1;
export const MESSAGE_TYPES = Object.freeze(['CARD_UPSERT', 'CARD_ACK', 'SWITCH_PRESS', 'ROOM_STATE', 'ROOM_CLOSED', 'HELLO', 'CARD_REPLY']);
export const SENDERS = Object.freeze(['ward', 'nurse']);
/** 환자 창이 병실 상태를 다시 알리는 간격(ms). */
export const ROOM_HEARTBEAT_MS = 10000;
/**
 * 간호사 창이 이 시간(ms) 동안 소식이 없는 환자 창의 병실 줄을 지운다. 창이 가려져 브라우저가 타이머를
 * 1분에 한 번으로 늦추는 경우에도 줄이 깜빡이지 않도록 심장 박동 간격보다 넉넉히 둔다.
 */
export const ROOM_STALE_MS = 90000;

/** 두 통로로 온 같은 메시지를 가려내려고 기억해 두는 메시지 번호 수. */
export const SEEN_MESSAGE_LIMIT = 400;

let midCounter = 0;
/** 메시지 번호: 창마다 다른 무작위 값 + 차례. 두 통로(브라우저 통로·중계)로 온 같은 메시지를 한 번만 처리하는 데 쓴다. */
function newMessageId() {
  midCounter += 1;
  return `${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36)}-${midCounter}`;
}

const isStr = (v) => typeof v === 'string' && v.length > 0;
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * 카드 형식 검사 (간호사 창이 받아들이는 최소 조건).
 * @param {any} card
 * @returns {boolean}
 */
export function isValidCard(card) {
  return !!card && typeof card === 'object' && isStr(card.id) && Number.isInteger(card.rev) && card.rev >= 1
    && CARD_KINDS.includes(card.kind) && isStr(card.room) && typeof card.text === 'string'
    && isNum(card.createdAt) && isNum(card.updatedAt)
    && (card.candidates === undefined || Array.isArray(card.candidates));
}

/**
 * 메시지를 만든다.
 * @param {string} type MESSAGE_TYPES 중 하나.
 * @param {object} body 종류별 내용.
 * @param {{from: 'ward'|'nurse', at?: number}} meta
 * @returns {object}
 */
export function makeMessage(type, body, { from, at = Date.now() } = {}) {
  if (!MESSAGE_TYPES.includes(type)) throw new Error(`모르는 메시지 종류: ${type}`);
  if (!SENDERS.includes(from)) throw new Error(`모르는 보낸 쪽: ${from}`);
  return { ...(body || {}), app: WARD_APP_ID, v: WARD_PROTOCOL_VERSION, type, from, at, mid: newMessageId() };
}

/**
 * 받은 메시지를 검사한다. 다른 프로그램·다른 판 형식·깨진 내용이면 null.
 * @param {any} data MessageEvent.data
 * @returns {object|null}
 */
export function parseMessage(data) {
  try {
    if (!data || typeof data !== 'object') return null;
    if (data.app !== WARD_APP_ID || data.v !== WARD_PROTOCOL_VERSION) return null;
    if (!MESSAGE_TYPES.includes(data.type) || !SENDERS.includes(data.from) || !isNum(data.at)) return null;
    switch (data.type) {
      case 'CARD_UPSERT':
        return data.from === 'ward' && isValidCard(data.card) ? data : null;
      case 'CARD_ACK':
        return data.from === 'nurse' && Array.isArray(data.cardIds) && data.cardIds.length > 0 && data.cardIds.every(isStr)
          ? data : null;
      case 'CARD_REPLY':
        return data.from === 'nurse' && Array.isArray(data.cardIds) && data.cardIds.length > 0 && data.cardIds.every(isStr)
          && NURSE_REPLY_IDS.includes(data.replyId) ? data : null;
      case 'SWITCH_PRESS':
        return data.from === 'nurse' ? data : null;
      case 'ROOM_STATE':
        return data.from === 'ward' && isStr(data.room) && !!data.state && typeof data.state === 'object'
          && (data.windowId === undefined || isStr(data.windowId)) ? data : null;
      case 'ROOM_CLOSED':
        return data.from === 'ward' && isStr(data.windowId) ? data : null;
      case 'HELLO':
        return data.from === 'nurse' ? data : null;
      default:
        return null;
    }
  } catch {
    return null;
  }
}

/**
 * 병실 채널을 연다. BroadcastChannel이 없으면(오래된 브라우저) 중계를 붙이기 전까지 보내기가 아무 일도 하지 않는다.
 * attachRelay로 중계 통로를 붙이면 두 통로로 함께 보내고, 어느 통로로 오든 같은 메시지는 한 번만 처리한다.
 * @param {(message: object) => void} onMessage 검사를 통과한, 상대 쪽이 보낸 메시지만 받는다.
 * @param {{from: 'ward'|'nurse', factory?: (name: string) => any, name?: string, onPeer?: (message: object) => void}} opts
 *   onPeer: 같은 쪽의 '다른 기기'가 보낸 메시지(중계로만 온다. 예: 다른 간호사 기기의 확인·답장). 없으면 버린다.
 *   같은 브라우저의 같은 쪽 창(예: 환자 창 두 개)이 보낸 것은 지금처럼 무시한다.
 * @returns {{available: boolean, post: (type: string, body?: object) => boolean, close: () => void,
 *   attachRelay: (options: object) => object|null, relayStatus: () => object|null}}
 */
export function openWardChannel(onMessage, { from, factory, name = WARD_CHANNEL_NAME, onPeer } = {}) {
  let channel = null;
  try {
    const make = factory || ((n) => new globalThis.BroadcastChannel(n));
    if (factory || typeof globalThis.BroadcastChannel === 'function') channel = make(name);
  } catch {
    channel = null;
  }
  let relay = null;
  const seen = new Set();
  const seenOrder = [];
  /** 처음 보는 메시지 번호면 기억하고 true. 번호가 없는 메시지(옛 창)는 늘 true. */
  const firstTime = (mid) => {
    if (!isStr(mid)) return true;
    if (seen.has(mid)) return false;
    seen.add(mid);
    seenOrder.push(mid);
    if (seenOrder.length > SEEN_MESSAGE_LIMIT) seen.delete(seenOrder.shift());
    return true;
  };
  const deliver = (data, via) => {
    const msg = parseMessage(data);
    if (!msg || !firstTime(msg.mid)) return;
    try {
      if (msg.from === from) {
        // 같은 쪽이 보낸 것: 같은 브라우저의 창(예: 환자 창 두 개)이면 무시, 중계로 온 다른 기기의 것이면 onPeer로.
        if (via === 'relay' && typeof onPeer === 'function') onPeer(msg);
        return;
      }
      onMessage(msg);
    } catch {
      /* 화면 처리 오류가 채널을 멈추지 않게 한다 */
    }
  };
  const listener = (event) => deliver(event?.data, 'local');
  try {
    channel?.addEventListener('message', listener);
  } catch {
    channel = null;
  }
  return {
    available: !!channel,
    post(type, body) {
      let message;
      try {
        message = makeMessage(type, body, { from });
      } catch {
        return false;
      }
      firstTime(message.mid); // 내가 보낸 것이 되돌아와도 다시 처리하지 않는다
      let sent = false;
      try {
        if (channel) {
          channel.postMessage(message);
          sent = true;
        }
      } catch {
        /* 브라우저 통로로 보내지 못해도 중계로는 보낸다 */
      }
      try {
        if (relay && relay.send(message)) sent = true;
      } catch {
        /* 중계로 보내지 못함 */
      }
      return sent;
    },
    /**
     * 중계 통로를 붙인다 (이미 있으면 바꾼다). options는 wardRelay.js openRelay와 같고 onMessage는 채널이 넣는다.
     * @param {{url: string, onStatus?: Function, WebSocketImpl?: any, setTimer?: Function, clearTimer?: Function}} options
     * @returns {object|null} openRelay 결과. 붙이지 못했으면 null.
     */
    attachRelay(options) {
      try {
        relay?.close();
        relay = options?.url ? openRelay({ ...options, onMessage: (data) => deliver(data, 'relay') }) : null;
        return relay;
      } catch {
        relay = null;
        return null;
      }
    },
    relayStatus: () => (relay ? relay.status() : null),
    close() {
      try {
        channel?.removeEventListener('message', listener);
        channel?.close();
      } catch {
        /* 이미 닫힘 */
      }
      channel = null;
      try {
        relay?.close();
      } catch {
        /* 이미 닫힘 */
      }
      relay = null;
    },
  };
}
