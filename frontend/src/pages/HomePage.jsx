// HomePage.jsx — 첫 화면(주소에 해시가 없을 때). 병실도우미 화면들과 응용 시연(키오스크)·영상 분석 도구로 가는 입구만 둔다.
// 환자·간호사·연습 화면은 새 탭으로 연다: 두 화면을 같은 주소의 두 창으로 띄워야 서로 통하기 때문이다.
// 인식 서버가 켜져 있는지는 GET /health로 한 번씩 물어 머리띠에 보인다(꺼져 있어도 연습 화면은 된다).

import React, { useEffect, useState } from 'react';

import { apiClient } from '../api/client';
import '../ward/ui.css';
import '../ward/home-ui.css';

/** 서버 상태를 다시 묻는 간격(ms)과 한 번 기다리는 시간(ms). */
const HEALTH_INTERVAL_MS = 10000;
const HEALTH_TIMEOUT_MS = 2500;

/** 서버 상태 표시 글. */
const SERVER_LABELS = Object.freeze({
  checking: '인식 서버 확인 중',
  up: '인식 서버 켜짐',
  down: '인식 서버 꺼짐 · 연습 화면은 열 수 있어요',
});

/** 병실도우미 화면 입구. primary는 크게 보이는 두 화면. */
const WARD_LINKS = Object.freeze([
  { href: '#ward', title: '환자 화면', desc: '입 모양이나 스위치로 요청을 보냅니다', icon: 'patient', primary: true, filled: true, newTab: true },
  { href: '#nurse', title: '간호사 화면', desc: '도착한 요청을 카드로 확인합니다', icon: 'nurse', primary: true, newTab: true },
  { href: '#ward?practice=1', title: '연습 화면', desc: '카메라 없이 화면 흐름만 봅니다', icon: 'practice', newTab: true },
  { href: '#enroll', title: '내 입 모양 등록', desc: '명령을 한 번씩 찍어 인식을 돕습니다', icon: 'enroll' },
  { href: '#lists', title: '내 목록 만들기', desc: '직접 쓴 문장으로 병실 화면을 씁니다', icon: 'lists' },
]);

/** 다른 곳에 응용해 보는 시연 입구. */
const DEMO_LINKS = Object.freeze([
  { href: '#kiosk', title: '키오스크 주문', desc: '문장 목록만 카페 메뉴로 바꿔, 입 모양으로 주문하면 메뉴 그림이 나옵니다', icon: 'kiosk' },
]);

/** 영상 분석 도구 입구. */
const TOOL_LINKS = Object.freeze([
  { href: '#record', title: '녹화해서 분석', desc: '웹캠으로 짧게 찍어 글로 바꿉니다', icon: 'record' },
  { href: '#upload', title: '영상 파일 분석', desc: '저장된 영상을 올려 글로 바꿉니다', icon: 'upload' },
]);

/** 아이콘 선 그림 (24×24, 글자색). */
const ICON_PATHS = Object.freeze({
  patient: <><path d="M3 18v-7a2 2 0 0 1 2-2h9a4 4 0 0 1 4 4v5" /><path d="M3 15h18M21 18v-5" /><circle cx="7.5" cy="6.5" r="2" /></>,
  nurse: <><rect x="4" y="5" width="16" height="15" rx="2.5" /><path d="M9 3.5h6v3H9zM12 10v6M9 13h6" /></>,
  practice: <><circle cx="12" cy="12" r="9" /><path d="m10 8.5 5.5 3.5-5.5 3.5z" /></>,
  enroll: <><circle cx="12" cy="12" r="9" /><path d="M8 13.5c1 1.7 2.4 2.5 4 2.5s3-.8 4-2.5" /><path d="M9 9.5h.01M15 9.5h.01" /></>,
  lists: <><path d="M9 6h11M9 12h11M9 18h11" /><path d="M4.5 6h.01M4.5 12h.01M4.5 18h.01" /></>,
  record: <><rect x="3" y="6" width="13" height="12" rx="2.5" /><path d="m16 10.5 5-3v9l-5-3z" /></>,
  kiosk: <><path d="M6 8h10l-1 11a2 2 0 0 1-2 1.8H9A2 2 0 0 1 7 19z" /><path d="M16 10h2a2 2 0 0 1 0 4h-1.5M9 3.5c-.8 1 .8 1.6 0 2.6M13 3.5c-.8 1 .8 1.6 0 2.6" /></>,
  upload: <><path d="M12 16V5M7.5 9.5 12 5l4.5 4.5" /><path d="M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16" /></>,
});

/**
 * 입구 카드 아이콘.
 * @param {{name: string}} props
 * @returns {JSX.Element}
 */
function HomeIcon({ name }) {
  return (
    <svg className="home-icon" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {ICON_PATHS[name] || null}
    </svg>
  );
}

/**
 * 입구 카드 하나 (링크).
 * @param {{link: {href: string, title: string, desc: string, icon: string, primary?: boolean, filled?: boolean, newTab?: boolean}}} props
 * @returns {JSX.Element}
 */
function HomeCard({ link }) {
  const tabProps = link.newTab ? { target: '_blank', rel: 'noopener' } : {};
  return (
    <a className={`home-card${link.primary ? ' is-primary' : ''}${link.filled ? ' is-filled' : ''}`} href={link.href} {...tabProps}>
      <HomeIcon name={link.icon} />
      <span className="home-card-text">
        <strong>{link.title}{link.newTab && <span className="home-newtab" aria-label="새 탭으로 열림"> ↗</span>}</strong>
        <span>{link.desc}</span>
      </span>
    </a>
  );
}

/**
 * 인식 서버가 켜져 있는지 주기적으로 묻는다.
 * @returns {'checking'|'up'|'down'}
 */
function useServerStatus() {
  const [status, setStatus] = useState('checking');
  useEffect(() => {
    let alive = true;
    const ask = async () => {
      // 가려진 탭에서는 묻지 않는다 (서버가 꺼져 있을 때 실패한 요청이 계속 쌓이지 않게).
      if (typeof document !== 'undefined' && document.hidden) return;
      try {
        await apiClient.get('/health', { timeout: HEALTH_TIMEOUT_MS });
        if (alive) setStatus('up');
      } catch {
        if (alive) setStatus('down');
      }
    };
    ask();
    const timer = setInterval(ask, HEALTH_INTERVAL_MS);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);
  return status;
}

/**
 * 첫 화면.
 * @returns {JSX.Element}
 */
export default function HomePage() {
  const server = useServerStatus();
  return (
    <div className="ward-app home-page">
      <div className="app-bar">
        <div className="app-brand">
          <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <rect x="2" y="2" width="28" height="24" rx="8" fill="currentColor" />
            <path d="M9 24v6l7-6" fill="currentColor" />
            <path d="M10 14h12M16 8v12" stroke="white" strokeWidth="3" strokeLinecap="round" />
          </svg>
          <div><strong>Silent Talk</strong><span>입 모양으로 전하는 한마디</span></div>
        </div>
        <p className={`home-server is-${server}`} role="status">
          <span className="home-server-dot" aria-hidden="true" />{SERVER_LABELS[server]}
        </p>
      </div>

      <main className="home-main">
        <header className="home-hero">
          <h1>어떤 화면을 열까요?</h1>
          <p>환자 화면과 간호사 화면은 같은 컴퓨터에서 두 창으로 열어 함께 씁니다.</p>
        </header>

        <section aria-labelledby="home-ward">
          <h2 id="home-ward">병실도우미</h2>
          <div className="home-grid is-two">
            {WARD_LINKS.filter((l) => l.primary).map((l) => <HomeCard key={l.href} link={l} />)}
          </div>
          <div className="home-grid is-three">
            {WARD_LINKS.filter((l) => !l.primary).map((l) => <HomeCard key={l.href} link={l} />)}
          </div>
        </section>

        <section aria-labelledby="home-demo">
          <h2 id="home-demo">다른 곳에 응용해 보기</h2>
          <div className="home-grid is-two">
            {DEMO_LINKS.map((l) => <HomeCard key={l.href} link={l} />)}
          </div>
        </section>

        <section aria-labelledby="home-tools">
          <h2 id="home-tools">영상 분석</h2>
          <div className="home-grid is-two">
            {TOOL_LINKS.map((l) => <HomeCard key={l.href} link={l} />)}
          </div>
          <p className="home-more">
            그 밖의 도구: <a href="#capture">파일럿 촬영</a> · <a href="#webcam">웹캠 실시간(실험)</a>
          </p>
        </section>

        <p className="home-note">시연용 연구 시제품 · 실제 환자 미검증</p>
      </main>
    </div>
  );
}
