// WardShell.jsx — 병실 도우미 화면(#ward·#nurse·#enroll·#lists)의 공통 틀: 위쪽 머리띠(이름·지금 화면·다른 화면 새 탭으로 열기).
// 업로드·녹화·촬영 같은 다른 화면은 이 틀을 쓰지 않는다. 버튼 묶음(nav)만 data-no-switch로 덮어 버튼 조작이 스위치 누름으로 잡히지 않게 하고,
// 이름 부분을 누르는 것은 환자 화면에서 스위치 누름으로 친다.
// 등록 화면이 녹화·저장 중이면 'ward-ui-navigation-lock' 이벤트로 알려 오고, 그동안 다른 화면 열기 버튼을 막는다.
// 환자 화면은 녹화·확인·선택 중이거나 확인 안 된 긴급 알림이 있으면 'ward-ui-home-lock'으로 알려 오고, 그동안 '처음 화면'만 막는다.

import React, { useEffect, useLayoutEffect, useState } from 'react';

import { blurAfterPointerClick } from '../record/pointerFocus';
import './ui.css';

/** 화면 이름 (머리띠 가운데 글자). */
const VIEW_LABELS = Object.freeze({ ward: '환자 화면', nurse: '간호사 화면', enroll: '입 모양 등록', lists: '내 목록 관리' });
/** 등록 화면이 화면 이동을 막고 있음을 알리는 이벤트 이름. */
export const NAVIGATION_LOCK_EVENT = 'ward-ui-navigation-lock';
/** 환자 화면이 '처음 화면' 버튼만 막고 있음을 알리는 이벤트 이름. detail: {locked:boolean, reason:string}. */
export const HOME_LOCK_EVENT = 'ward-ui-home-lock';
/** 환자 화면이 '크게 보기'(머리띠 숨김)·어두운 화면을 알리는 이벤트 이름. detail: {focus:boolean, dark:boolean}. */
export const PATIENT_MODE_EVENT = 'ward-ui-patient-mode';

/**
 * 같은 주소의 다른 병실 화면을 새 탭으로 연다 (BroadcastChannel은 같은 주소끼리만 통하므로 경로를 그대로 쓴다).
 * @param {string} hash '#nurse' 같은 해시.
 */
function openInNewTab(hash) {
  try {
    const loc = globalThis.location;
    globalThis.open?.(`${loc.pathname}${hash}`, '_blank', 'noopener');
  } catch {
    /* 새 탭을 열지 못하면 그대로 둔다 */
  }
}

/**
 * '처음 화면'으로 떠나기 직전에 알리는 이벤트 이름 (취소할 수 있다).
 * 내 목록 화면처럼 저장하지 않은 내용이 있는 화면이 듣고, 사용자가 버리지 않겠다고 하면 preventDefault로 막는다.
 */
export const BEFORE_LEAVE_EVENT = 'ward-ui-before-leave';

/**
 * 같은 탭에서 첫 화면으로 간다 (해시를 지우면 App이 hashchange로 화면을 바꾼다).
 * 떠나기 전에 BEFORE_LEAVE_EVENT를 보내고, 듣는 화면이 막으면 그대로 머문다.
 */
function goHome() {
  try {
    const leave = new CustomEvent(BEFORE_LEAVE_EVENT, { cancelable: true });
    if (!globalThis.dispatchEvent(leave)) return;
    globalThis.location.hash = '';
  } catch {
    /* 주소를 바꾸지 못하면 그대로 둔다 */
  }
}

/**
 * 병실 화면 공통 틀.
 * @param {{view: 'ward'|'nurse'|'enroll'|'lists', children: React.ReactNode}} props
 * @returns {JSX.Element}
 */
export default function WardShell({ view, children }) {
  const [lock, setLock] = useState({ locked: false, reason: '' });
  const [homeLock, setHomeLock] = useState({ locked: false, reason: '' });
  const [mode, setMode] = useState({ focus: false, dark: false });

  // 듣기는 useLayoutEffect로 먼저 건다: 환자 화면(자식)의 useEffect가 첫 화면에서 보내는 알림(어두운 화면 등)을 놓치지 않게.
  useLayoutEffect(() => {
    const onLock = (event) => {
      const detail = event?.detail || {};
      setLock({ locked: detail.locked === true, reason: String(detail.reason || '') });
    };
    const onHomeLock = (event) => {
      const detail = event?.detail || {};
      setHomeLock({ locked: detail.locked === true, reason: String(detail.reason || '') });
    };
    const onMode = (event) => {
      const detail = event?.detail || {};
      setMode({ focus: detail.focus === true, dark: detail.dark === true });
    };
    window.addEventListener(NAVIGATION_LOCK_EVENT, onLock);
    window.addEventListener(HOME_LOCK_EVENT, onHomeLock);
    window.addEventListener(PATIENT_MODE_EVENT, onMode);
    return () => {
      window.removeEventListener(NAVIGATION_LOCK_EVENT, onLock);
      window.removeEventListener(HOME_LOCK_EVENT, onHomeLock);
      window.removeEventListener(PATIENT_MODE_EVENT, onMode);
    };
  }, []);
  // 화면이 바뀌면 이전 화면의 막음을 풀어 둔다 (등록·환자 화면은 내릴 때도 풀어 준다).
  useEffect(() => {
    setLock({ locked: false, reason: '' });
    setHomeLock({ locked: false, reason: '' });
    if (view !== 'ward') setMode({ focus: false, dark: false });
  }, [view]);

  const otherHash = view === 'nurse' ? '#ward' : '#nurse';
  const homeBlocked = lock.locked || homeLock.locked;
  const homeReason = lock.locked ? lock.reason : homeLock.reason;
  return (
    <div className={`ward-app${mode.focus ? ' is-focus' : ''}${mode.dark ? ' is-dark' : ''}`}>
      <div className="app-bar">
        <div className="app-brand">
          <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <rect x="2" y="2" width="28" height="24" rx="8" fill="currentColor" />
            <path d="M9 24v6l7-6" fill="currentColor" />
            <path d="M10 14h12M16 8v12" stroke="white" strokeWidth="3" strokeLinecap="round" />
          </svg>
          <div><strong>병실도우미</strong><span>입 모양으로 전하는 한마디</span></div>
        </div>
        {/* 마우스로 누른 버튼의 포커스를 풀어 준다: 남아 있으면 뒤이은 스위치(키) 누름이 그 버튼으로 가서 긴급 호출 3번 누르기도 막힌다. */}
        <nav aria-label="다른 시연 화면 열기" title={lock.locked ? lock.reason : undefined} data-no-switch onClick={blurAfterPointerClick}>
          <span className="app-current">{VIEW_LABELS[view] || ''}</span>
          {/* 간호사 화면에는 두지 않는다: 잘못 눌러 요청을 받는 화면을 벗어나지 않게. 환자 화면은 진행 중인 요청이 있으면 막는다(HOME_LOCK_EVENT). */}
          {(view === 'ward' || view === 'enroll' || view === 'lists') && (
            <button type="button" disabled={homeBlocked} title={homeBlocked && homeReason ? homeReason : undefined}
              onClick={goHome}>처음 화면</button>
          )}
          <button type="button" disabled={lock.locked} onClick={() => openInNewTab(otherHash)}>
            {view === 'nurse' ? '환자 화면 열기' : '간호사 화면 열기'} <span aria-hidden="true">↗</span>
          </button>
          <button type="button" disabled={lock.locked} onClick={() => openInNewTab('#ward?practice=1')}>
            연습 화면 열기 <span aria-hidden="true">↗</span>
          </button>
        </nav>
      </div>
      {children}
    </div>
  );
}
