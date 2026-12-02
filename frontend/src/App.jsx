// App.jsx — 루트 컴포넌트.
// 첫 화면(HomePage)에서 병실도우미·영상 분석 화면으로 간다. SCR-01(UploadPage) ↔ SCR-02(ResultPage) 상태 기반 라우팅 + 녹화→분석(RecordPage, 6단계).

import React, { useEffect, useState } from 'react';

import CapturePage from './pages/CapturePage';
import EnrollPage from './pages/EnrollPage';
import HomePage from './pages/HomePage';
import KioskPage from './pages/KioskPage';
import ListsPage from './pages/ListsPage';
import NursePage from './pages/NursePage';
import RecordPage from './pages/RecordPage';
import ResultPage from './pages/ResultPage';
import UploadPage from './pages/UploadPage';
import WardPage from './pages/WardPage';
import WebcamPage from './pages/WebcamPage';
import WardShell from './ward/WardShell';

// URL 해시로 바로 여는 화면. #capture: 파일럿 촬영, #record: 녹화→분석,
// #ward: 병실 무음 도우미 환자 화면(#ward?practice=1 연습 모드), #nurse: 간호사실 화면,
// #enroll: 내 입 모양 등록 화면(#enroll?profile=이름, 병실 화면 설정에서 연다), #lists: 내 명령 목록 만들기·고치기 화면,
// #upload: 영상 파일 분석, #webcam: 웹캠 실시간(실험), #kiosk: 키오스크 응용 시연(카페 메뉴를 입 모양으로 주문). 해시가 없으면 첫 화면이다.
const HASH_VIEWS = {
  '#capture': 'capture', '#record': 'record', '#ward': 'ward', '#nurse': 'nurse', '#enroll': 'enroll', '#lists': 'lists',
  '#upload': 'upload', '#webcam': 'webcam', '#kiosk': 'kiosk',
};

/** 화면별 탭 제목. 간호사 화면은 NursePage가 미확인 카드 수와 함께 직접 정한다. */
const APP_NAME = 'Silent Talk';
const VIEW_TITLES = Object.freeze({
  home: APP_NAME,
  ward: '환자 화면 — 병실도우미',
  enroll: '내 입 모양 등록 — 병실도우미',
  lists: '내 목록 — 병실도우미',
  record: `녹화해서 분석 — ${APP_NAME}`,
  upload: `영상 파일 분석 — ${APP_NAME}`,
  result: `분석 결과 — ${APP_NAME}`,
  capture: `파일럿 촬영 — ${APP_NAME}`,
  webcam: `웹캠 실시간 — ${APP_NAME}`,
  kiosk: `키오스크 시연 — ${APP_NAME}`,
});

/** 현재 URL 해시에 해당하는 화면 (없으면 첫 화면). 해시 뒤의 '?옵션'은 화면 이름에서 뺀다. */
function viewFromHash() {
  const hash = String(globalThis.location?.hash || '').split('?')[0];
  return HASH_VIEWS[hash] || 'home';
}

/**
 * 주소창 해시를 화면과 맞춘다 (hashchange를 일으키지 않도록 replaceState 사용).
 * @param {string} hash '#record' 같은 해시 또는 ''.
 */
function syncHash(hash) {
  try {
    const loc = globalThis.location;
    if (!loc || loc.hash === hash) return;
    globalThis.history?.replaceState(null, '', `${loc.pathname}${loc.search}${hash}`);
  } catch {
    // 해시 갱신 실패는 화면 전환에 영향 없음
  }
}

/**
 * 애플리케이션 루트.
 * 첫 화면 ↔ 업로드 ↔ 결과 ↔ 웹캠 ↔ 촬영 ↔ 녹화 화면을 상태 기반으로 전환한다.
 * @returns {JSX.Element}
 */
export default function App() {
  // 'home' | 'upload' | 'result' | 'webcam' | 'capture' | 'record' | 'ward' | 'nurse' | 'enroll' | 'lists'
  const [view, setView] = useState(viewFromHash);
  const [payload, setPayload] = useState(null); // { sessionId, fileName, results, warnings, model, origin }

  // 주소창에서 #capture / #record 를 붙이거나 지우면 화면을 바꾼다.
  useEffect(() => {
    const onHash = () => setView(viewFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  // 화면이 바뀌면 탭 제목을 맞추고 맨 위에서 시작한다 (이전 화면의 스크롤 위치가 남지 않게).
  useEffect(() => {
    try {
      if (view !== 'nurse' && VIEW_TITLES[view]) document.title = VIEW_TITLES[view];
      window.scrollTo(0, 0);
    } catch {
      // 제목·스크롤 맞추기 실패는 화면 전환에 영향 없음
    }
  }, [view]);

  const goHome = () => {
    syncHash('');
    setView('home');
  };

  const goUpload = () => {
    syncHash('#upload');
    setView('upload');
  };

  const goWebcam = () => {
    syncHash('#webcam');
    setView('webcam');
  };

  const goCapture = () => {
    syncHash('#capture');
    setView('capture');
  };

  const goRecord = () => {
    syncHash('#record');
    setView('record');
  };

  const handleComplete = (result) => {
    setPayload(result);
    setView('result');
  };

  const handleNewFile = () => {
    const origin = payload?.origin;
    setPayload(null);
    if (origin === 'record') goRecord();
    else goUpload();
  };

  // 병실 도우미 화면(환자·간호사·등록·내 목록)은 공통 머리띠(WardShell) 안에 그린다.
  if (view === 'ward' || view === 'nurse' || view === 'enroll' || view === 'lists') {
    let ward;
    if (view === 'ward') ward = <WardPage />;
    else if (view === 'nurse') ward = <NursePage />;
    else if (view === 'enroll') ward = <EnrollPage />;
    else ward = <ListsPage />;
    return <WardShell view={view}>{ward}</WardShell>;
  }

  // 키오스크 응용 시연도 병실 화면과 같은 모양(.ward-app)을 스스로 그린다.
  if (view === 'kiosk') return <KioskPage />;

  let screen;
  if (view === 'capture') {
    screen = <CapturePage onBack={goUpload} onHome={goHome} />;
  } else if (view === 'record') {
    screen = <RecordPage onComplete={handleComplete} onBack={goUpload} onHome={goHome} />;
  } else if (view === 'webcam') {
    screen = <WebcamPage onBack={goUpload} onHome={goHome} />;
  } else if (view === 'result' && payload) {
    screen = (
      <ResultPage
        fileName={payload.fileName}
        results={payload.results}
        warnings={payload.warnings}
        model={payload.model}
        origin={payload.origin}
        onNewFile={handleNewFile}
        onHome={goHome}
      />
    );
  } else if (view === 'upload') {
    screen = (
      <UploadPage
        onComplete={handleComplete}
        onWebcam={goWebcam}
        onCapture={goCapture}
        onRecord={goRecord}
        onHome={goHome}
      />
    );
  } else {
    // 첫 화면은 병실 화면과 같은 모양(.ward-app)을 쓰므로 아래 Tailwind 바탕으로 싸지 않는다.
    return <HomePage />;
  }

  return <div className="min-h-screen bg-white text-gray-900">{screen}</div>;
}
