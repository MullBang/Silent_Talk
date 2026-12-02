// wardReply.js — 간호사 답장(간호사 창 → 환자 창) 문구와 고르는 규칙 (node --test로 검사).
// 답장은 미리 정한 문장 가운데 하나만 보낸다(자유 글 없음). 답장을 보내면 그 카드는 확인한 것으로도 처리한다.
// 환자 화면에는 답장을 띠로 크게 보이고, 음성 읽기를 켰으면 읽어 준다. 치료 설명·동의에는 쓰지 않는다.

/** 환자 화면에 답장 띠를 보이는 시간(ms). */
export const REPLY_NOTICE_MS = 20000;

/**
 * 답장 종류.
 * - label: 간호사 화면 버튼 글자, patient: 환자 화면에 보이는 문장.
 * - skipKinds: 이 카드 종류에는 버튼을 보이지 않는다.
 *   '5분 안에'는 긴급·긴급 호출·긴급 가능성 카드에 쓰지 않는다(기다리라는 답을 긴급에 보내지 않게).
 *   '다시 말해 주세요'는 내용이 분명한 긴급 카드에 쓰지 않는다.
 */
export const NURSE_REPLIES = Object.freeze([
  Object.freeze({ id: 'coming', label: '곧 갈게요', patient: '곧 갈게요', skipKinds: Object.freeze([]) }),
  Object.freeze({
    id: 'wait5', label: '5분 안에 갈게요', patient: '5분 안에 갈게요 · 조금만 기다려 주세요',
    skipKinds: Object.freeze(['emergency', 'emergency_call', 'emergency_possible']),
  }),
  Object.freeze({ id: 'again', label: '다시 말해 주세요', patient: '다시 한 번 말해 주세요', skipKinds: Object.freeze(['emergency']) }),
]);

/** 답장 ID 목록 (채널 메시지 검사용). */
export const NURSE_REPLY_IDS = Object.freeze(NURSE_REPLIES.map((r) => r.id));

/**
 * ID로 답장을 찾는다.
 * @param {any} id
 * @returns {{id:string, label:string, patient:string, skipKinds:ReadonlyArray<string>}|null}
 */
export function replyById(id) {
  return NURSE_REPLIES.find((r) => r.id === id) || null;
}

/**
 * 이 카드에 보일 답장 버튼. 이미 답장한 카드, 환자가 취소를 요청한 카드에는 보이지 않는다.
 * @param {object} card 간호사 카드.
 * @returns {Array<{id:string, label:string, patient:string}>}
 */
export function replyOptionsFor(card) {
  try {
    if (!card || card.reply || card.cancelRequested) return [];
    return NURSE_REPLIES.filter((r) => !r.skipKinds.includes(card.kind));
  } catch {
    return [];
  }
}

/**
 * 환자 화면 답장 띠 글자. 어떤 요청에 대한 답인지 알 수 있으면 함께 적는다.
 * @param {string} replyId
 * @param {string} [requestText] 답장을 받은 요청의 화면 문장 (모르면 빈 문자열).
 * @returns {string}
 */
export function replyNoticeText(replyId, requestText = '') {
  const reply = replyById(replyId);
  if (!reply) return '';
  const about = String(requestText || '').trim();
  return about ? `간호사: ${reply.patient} (‘${about}’)` : `간호사: ${reply.patient}`;
}

/**
 * 음성으로 읽을 문장.
 * @param {string} replyId
 * @returns {string}
 */
export function replySpeakText(replyId) {
  const reply = replyById(replyId);
  return reply ? `간호사가 답했어요. ${reply.patient.replace(' · ', '. ')}` : '';
}
