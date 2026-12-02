// wardRelay.js — 병실 화면 중계(서버 WebSocket) 연결 (node --test로 검사).
// 환자 화면과 간호사 화면이 다른 기기에 있을 때 쓰는 두 번째 통로다. 같은 브라우저의 창끼리 쓰는 통로(BroadcastChannel)는
// 그대로 두고, 중계 서버(server/ward_relay.py, 실행_거르기서버*.cmd로 켠다)가 켜져 있을 때만 함께 쓴다. 서버는 메시지를 그대로 전달만 한다.
//
// 순서: probeRelay(fetch, relayInfoBase(인식 서버 주소))로 서버가 중계를 하는지 묻고 → relayUrl()로 주소를 만들고 → openRelay()로 연결을 유지한다.

/**
 * 중계 안내 주소. 이 PC의 화면은 인식 서버 주소(http://localhost:8000)로 묻고, 다른 기기는 인식 서버가 준 화면을 쓰므로
 * 화면과 같은 주소로 묻는다(relayInfoBase).
 */
export const RELAY_INFO_PATH = '/api/ward/relay-info';
/** 다른 기기가 여는 주소에 붙는 접속 코드 이름 (예: http://192.168.0.10:8000/?relay_code=123456#nurse). */
export const RELAY_CODE_PARAM = 'relay_code';
/** 다시 연결을 시도하는 간격(ms): 처음과 최대. */
export const RELAY_RETRY_MIN_MS = 1000;
export const RELAY_RETRY_MAX_MS = 5000;
/** 한 번도 연결되지 못한 채 이만큼 실패하면 그만 시도한다(주소·접속 코드가 틀린 경우). */
export const RELAY_MAX_FIRST_FAILURES = 5;

/** 연결 상태. off = 중계 없음(서버가 중계를 하지 않음), failed = 한 번도 연결하지 못하고 포기. */
export const RELAY_STATES = Object.freeze(['off', 'connecting', 'open', 'closed', 'failed']);

/**
 * 중계 안내를 물을 주소 앞부분. 인식 서버 주소가 'http://localhost:8000'처럼 전체 주소이면 그 주소로 묻고,
 * '/'나 빈 값(화면을 준 서버가 곧 인식 서버: 다른 기기가 여는 화면)이면 화면과 같은 주소('')로 묻는다.
 * @param {string|null|undefined} apiBase 인식 서버 주소 (apiClient.defaults.baseURL).
 * @returns {string}
 */
export function relayInfoBase(apiBase) {
  try {
    const base = String(apiBase || '').trim().replace(/\/+$/, '');
    return /^https?:\/\/[^/]/i.test(base) ? base : '';
  } catch {
    return '';
  }
}

/**
 * 서버가 중계를 하는지 묻는다. 원본 서버·서버 꺼짐·형식이 다른 응답이면 null(중계 없음).
 * @param {Function} [fetchImpl] fetch (시험용 주입).
 * @param {string} [base] 주소 앞부분 (기본은 화면과 같은 주소).
 * @returns {Promise<{wsPath:string, port:number, lan:boolean, tunnel:boolean, codeRequired:boolean, sameOrigin:boolean,
 *   nurseUrls:string[], nursePath:string|null}|null>}
 *   sameOrigin: 다른 기기(같은 와이파이 주소·터널 주소로 연 화면)는 화면을 받은 주소 그대로 중계에 붙는다.
 *   nurseUrls·nursePath: 이 PC의 화면에만 온다(다른 기기에서 간호사 화면을 여는 주소, 주소 뒤에 붙일 부분).
 */
export async function probeRelay(fetchImpl = globalThis.fetch, base = '') {
  try {
    if (typeof fetchImpl !== 'function') return null;
    const res = await fetchImpl(`${base}${RELAY_INFO_PATH}`, { cache: 'no-store' });
    if (!res || !res.ok) return null;
    const data = await res.json();
    if (!data || data.relay !== true || typeof data.ws_path !== 'string' || !data.ws_path.startsWith('/')
      || !Number.isInteger(data.port) || data.port < 1 || data.port > 65535) return null;
    return {
      wsPath: data.ws_path,
      port: data.port,
      lan: data.lan === true,
      tunnel: data.tunnel === true,
      codeRequired: data.code_required === true,
      sameOrigin: data.same_origin === true,
      nurseUrls: Array.isArray(data.nurse_urls) ? data.nurse_urls.filter((u) => typeof u === 'string') : [],
      nursePath: typeof data.nurse_path === 'string' ? data.nurse_path : null,
    };
  } catch {
    return null;
  }
}

/**
 * 주소창의 접속 코드 (없으면 null). 숫자·영문 4~32자만 받는다.
 * @param {{search?: string}|null|undefined} location
 * @returns {string|null}
 */
export function readRelayCode(location) {
  try {
    const code = new URLSearchParams(String(location?.search || '')).get(RELAY_CODE_PARAM);
    return code && /^[0-9A-Za-z]{4,32}$/.test(code) ? code : null;
  } catch {
    return null;
  }
}

/**
 * 중계 통로 주소.
 * - 이 PC의 화면: 화면을 연 호스트의 중계 포트로 붙는다(localhost는 127.0.0.1로: 서버가 IPv4로만 열려 있다).
 * - 다른 기기의 화면(info.sameOrigin): 화면을 받은 주소 그대로 붙는다. 터널 주소(https)는 포트가 따로 없고 wss를 쓴다.
 * @param {{wsPath:string, port:number, sameOrigin?: boolean}} info probeRelay 결과.
 * @param {{protocol?: string, hostname?: string, host?: string}} location
 * @param {'ward'|'nurse'} role
 * @param {string|null} [code] 접속 코드 (다른 기기만 필요).
 * @returns {string|null}
 */
export function relayUrl(info, location, role, code = null) {
  try {
    const rawHost = String(location?.hostname || '');
    if (!info || !rawHost || (role !== 'ward' && role !== 'nurse')) return null;
    const host = rawHost === 'localhost' ? '127.0.0.1' : rawHost;
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const query = new URLSearchParams({ role });
    if (code) query.set('code', code);
    if (info.sameOrigin) {
      const sameHost = String(location.host || '');
      return sameHost ? `${scheme}://${sameHost}${info.wsPath}?${query}` : null;
    }
    return `${scheme}://${host.includes(':') && !host.startsWith('[') ? `[${host}]` : host}:${info.port}${info.wsPath}?${query}`;
  } catch {
    return null;
  }
}

/**
 * 중계 연결을 열고 끊기면 다시 붙는다.
 * @param {{url: string, onMessage: (data: object) => void,
 *   onStatus?: (status: {state: string, ward: number|null, nurse: number|null}, event: 'open'|'presence'|'close'|'failed') => void,
 *   WebSocketImpl?: any, setTimer?: Function, clearTimer?: Function}} options
 *   onMessage는 화면 메시지(JSON 객체)만 받는다. 서버의 연결 수 알림은 onStatus로 간다.
 * @returns {{send: (message: object) => boolean, close: () => void, status: () => {state:string, ward:number|null, nurse:number|null}}}
 */
export function openRelay({ url, onMessage, onStatus, WebSocketImpl = globalThis.WebSocket,
  setTimer = globalThis.setTimeout, clearTimer = globalThis.clearTimeout } = {}) {
  let socket = null;
  let stopped = false;
  let timer = null;
  let delay = RELAY_RETRY_MIN_MS;
  let everOpen = false;
  let failures = 0;
  let status = { state: 'connecting', ward: null, nurse: null };

  const report = (event) => {
    try {
      onStatus?.({ ...status }, event);
    } catch {
      /* 화면 처리 오류가 연결을 멈추지 않게 한다 */
    }
  };

  const connect = () => {
    if (stopped) return;
    timer = null;
    let ws;
    try {
      ws = new WebSocketImpl(url);
    } catch {
      ws = null;
    }
    if (!ws) {
      onClose(null);
      return;
    }
    socket = ws;
    ws.onopen = () => {
      if (stopped || socket !== ws) return;
      everOpen = true;
      failures = 0;
      delay = RELAY_RETRY_MIN_MS;
      status = { state: 'open', ward: null, nurse: null };
      report('open');
    };
    ws.onmessage = (event) => {
      if (stopped || socket !== ws) return;
      let data;
      try {
        data = JSON.parse(String(event?.data ?? ''));
      } catch {
        return;
      }
      if (!data || typeof data !== 'object') return;
      if (data.relay !== undefined) {
        if (data.relay === 'presence' && Number.isInteger(data.ward) && Number.isInteger(data.nurse)) {
          status = { ...status, ward: data.ward, nurse: data.nurse };
          report('presence');
        }
        return;
      }
      try {
        onMessage?.(data);
      } catch {
        /* 화면 처리 오류가 연결을 멈추지 않게 한다 */
      }
    };
    ws.onerror = () => { /* 닫힘 처리(onclose)에서 다시 붙는다 */ };
    ws.onclose = () => onClose(ws);
  };

  function onClose(ws) {
    if (stopped || (ws && socket !== ws)) return;
    socket = null;
    if (!everOpen) {
      failures += 1;
      if (failures >= RELAY_MAX_FIRST_FAILURES) {
        status = { state: 'failed', ward: null, nurse: null };
        report('failed');
        return;
      }
    }
    const wasOpen = status.state === 'open';
    status = { state: everOpen ? 'closed' : 'connecting', ward: null, nurse: null };
    if (wasOpen) report('close');
    timer = setTimer(connect, delay);
    delay = Math.min(RELAY_RETRY_MAX_MS, delay * 2);
  }

  connect();
  return {
    send(message) {
      try {
        if (stopped || !socket || status.state !== 'open') return false;
        socket.send(JSON.stringify(message));
        return true;
      } catch {
        return false;
      }
    },
    close() {
      stopped = true;
      try {
        if (timer !== null) clearTimer(timer);
        socket?.close();
      } catch {
        /* 이미 닫힘 */
      }
      socket = null;
      timer = null;
    },
    status: () => ({ ...status }),
  };
}

/**
 * 연결 상태 안내 문구 (간호사·환자 화면 공통). 보일 것이 없으면 null.
 * @param {{state: string, ward: number|null, nurse: number|null}|null} status
 * @param {'ward'|'nurse'} role 이 화면의 역할.
 * @returns {{text: string, warn: boolean}|null}
 */
export function relayNotice(status, role) {
  if (!status || status.state === 'off' || status.state === 'connecting') return null;
  if (status.state === 'failed') {
    return { text: '서버에 연결하지 못했어요 · 주소와 접속 코드를 확인하고 서버가 켜져 있는지 봐 주세요', warn: true };
  }
  if (status.state === 'closed') {
    return { text: '다른 기기와의 연결이 끊겼어요 · 다시 연결하는 중 (같은 PC의 창끼리는 그대로 됩니다)', warn: true };
  }
  const ward = Number.isInteger(status.ward) ? status.ward : null;
  const nurse = Number.isInteger(status.nurse) ? status.nurse : null;
  if (role === 'nurse') {
    if (ward === 0) return { text: '다른 기기 연결 켜짐 · 연결된 환자 화면이 없어요', warn: true };
    return { text: `다른 기기 연결 켜짐${ward === null ? '' : ` · 환자 화면 ${ward}대`}${nurse === null ? '' : ` · 간호사 화면 ${nurse}대`}`, warn: false };
  }
  if (nurse === 0) return { text: '다른 기기 연결 켜짐 · 연결된 간호사 화면이 없어요', warn: true };
  return { text: `다른 기기 연결 켜짐${nurse === null ? '' : ` · 간호사 화면 ${nurse}대`}`, warn: false };
}
