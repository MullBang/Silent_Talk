// ToolShell.jsx — 업로드·녹화·결과 화면의 공통 틀: 병실 화면과 같은 머리띠(이름·지금 화면·이동 버튼)와 바탕.
// 색·글꼴은 ward/ui.css(.ward-app, .app-bar)를 그대로 쓴다.

import React from 'react';

import { blurAfterPointerClick } from '../record/pointerFocus';
import '../ward/ui.css';

/**
 * 프로그램 표시(말풍선 안의 십자).
 * @param {{size?: number}} props
 * @returns {JSX.Element}
 */
export function BrandMark({ size = 30 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="28" height="24" rx="8" fill="currentColor" />
      <path d="M9 24v6l7-6" fill="currentColor" />
      <path d="M10 14h12M16 8v12" stroke="white" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

/**
 * 영상 분석 화면 공통 틀.
 * @param {object} props
 * @param {string} props.current 지금 화면 이름 (머리띠에 보인다).
 * @param {() => void} [props.onHome] 첫 화면으로 가기 (있으면 '처음 화면' 버튼을 보인다).
 * @param {boolean} [props.homeDisabled] 업로드·분석 중처럼 화면을 떠나면 안 될 때 버튼을 막는다.
 * @param {React.ReactNode} [props.actions] 머리띠에 더 둘 버튼.
 * @param {boolean} [props.wide] 넓은 본문 (녹화 화면의 두 단 배치).
 * @param {React.ReactNode} props.children
 * @returns {JSX.Element}
 */
export default function ToolShell({ current, onHome, homeDisabled = false, actions, wide = false, children }) {
  return (
    <div className="ward-app">
      <div className="app-bar">
        <div className="app-brand">
          <BrandMark />
          <div><strong>Silent Talk</strong><span>입 모양으로 전하는 한마디</span></div>
        </div>
        {/* 마우스로 누른 버튼의 포커스를 풀어 준다: 남아 있으면 녹화 화면의 스페이스바(시작·정지)가 그 버튼으로 간다. */}
        <nav aria-label="화면 이동" onClick={blurAfterPointerClick}>
          <span className="app-current">{current}</span>
          {actions}
          {onHome && <button type="button" onClick={onHome} disabled={homeDisabled}>처음 화면</button>}
        </nav>
      </div>
      <main className={`mx-auto w-full px-4 pb-12 pt-7 sm:px-7 ${wide ? 'max-w-[1180px]' : 'max-w-[760px]'}`} style={{ wordBreak: 'keep-all' }}>
        {children}
      </main>
    </div>
  );
}
