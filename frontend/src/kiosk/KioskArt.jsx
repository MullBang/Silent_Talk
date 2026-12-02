// KioskArt.jsx — 키오스크 시연 메뉴의 간단한 그림 (120×120 SVG, 외부 파일 없음). 이름표(key)는 menu.json과 같다.

import React from 'react';

/** 김(따뜻한 음료 위). */
const STEAM = (
  <path d="M46 26c-5-6 5-9 0-16M60 24c-5-6 5-9 0-16M74 26c-5-6 5-9 0-16" fill="none" stroke="#b6c2d2" strokeWidth="3" strokeLinecap="round" />
);

/** 그림 조각 (이름표별). */
const ART = Object.freeze({
  iced_americano: (
    <>
      <path d="M36 30h48l-6 75a6 6 0 0 1-6 5H48a6 6 0 0 1-6-5z" fill="#eef4fb" stroke="#8aa3c2" strokeWidth="3" strokeLinejoin="round" />
      <path d="M74 6 62 62" stroke="#e11d48" strokeWidth="5" strokeLinecap="round" />
      <path d="M39 44h42l-4.8 60a4 4 0 0 1-4 3.5H47.8a4 4 0 0 1-4-3.5z" fill="#5b3a1f" />
      <rect x="45" y="50" width="16" height="16" rx="3.5" transform="rotate(-12 53 58)" fill="#dbeafe" opacity=".9" />
      <rect x="62" y="57" width="15" height="15" rx="3.5" transform="rotate(11 69.5 64.5)" fill="#dbeafe" opacity=".82" />
      <rect x="50" y="76" width="15" height="15" rx="3.5" transform="rotate(7 57.5 83.5)" fill="#dbeafe" opacity=".7" />
      <path d="M42.5 36 46 92" stroke="#fff" strokeWidth="3" strokeLinecap="round" opacity=".55" />
    </>
  ),
  cafe_latte: (
    <>
      {STEAM}
      <ellipse cx="58" cy="104" rx="42" ry="7" fill="#d7dfeb" />
      <path d="M88 54h6a12 12 0 0 1 0 24h-9" fill="none" stroke="#c96f3b" strokeWidth="7" strokeLinecap="round" />
      <path d="M25 42h66v28a28 28 0 0 1-28 28H53a28 28 0 0 1-28-28z" fill="#e0844a" />
      <ellipse cx="58" cy="42" rx="33" ry="8.5" fill="#f3d9b8" stroke="#c96f3b" strokeWidth="3" />
      <path d="M58 47.5c-7-4-9-7.5-5-9 2.2-.8 4 .4 5 2 1-1.6 2.8-2.8 5-2 4 1.5 2 5-5 9z" fill="#fffaf2" />
    </>
  ),
  strawberry_smoothie: (
    <>
      <path d="M52 6 57 40" stroke="#16a34a" strokeWidth="5" strokeLinecap="round" />
      <path d="M36 36h48l-6 68a7 7 0 0 1-7 6H49a7 7 0 0 1-7-6z" fill="#f9a8c4" stroke="#e2709c" strokeWidth="3" strokeLinejoin="round" />
      <path d="M33 37c1-10 12-10 15-4 3-9 17-9 20 0 4-7 17-6 19 4z" fill="#ffe4ee" stroke="#e2709c" strokeWidth="3" strokeLinejoin="round" />
      <circle cx="50" cy="60" r="2.2" fill="#ffe4ee" /><circle cx="66" cy="72" r="2.2" fill="#ffe4ee" />
      <circle cx="54" cy="88" r="2.2" fill="#ffe4ee" /><circle cx="70" cy="54" r="2.2" fill="#ffe4ee" />
      <path d="M90 16c8 0 12 5 11 12-1 7-6 12-11 14-5-2-10-7-11-14-1-7 3-12 11-12z" fill="#ef4444" />
      <path d="M83 17l7 4 7-4-2 7H85z" fill="#16a34a" />
      <circle cx="86" cy="29" r="1.3" fill="#fecaca" /><circle cx="93" cy="27" r="1.3" fill="#fecaca" /><circle cx="90" cy="35" r="1.3" fill="#fecaca" />
    </>
  ),
  lemon_tea: (
    <>
      {STEAM}
      <path d="M88 54h5a11 11 0 0 1 0 24h-8" fill="none" stroke="#8aa3c2" strokeWidth="6" strokeLinecap="round" />
      <path d="M27 38h62v40a22 22 0 0 1-22 22H49a22 22 0 0 1-22-22z" fill="#eef4fb" stroke="#8aa3c2" strokeWidth="3" />
      <path d="M30 50h56v28a19 19 0 0 1-19 19H49a19 19 0 0 1-19-19z" fill="#f2b33d" />
      <circle cx="53" cy="70" r="14" fill="#fde047" stroke="#fffbe6" strokeWidth="3" />
      <path d="M53 58v24M41 70h24M44.5 61.5l17 17M61.5 61.5l-17 17" stroke="#fffbe6" strokeWidth="2" strokeLinecap="round" />
      <circle cx="53" cy="70" r="2.5" fill="#fffbe6" />
    </>
  ),
  orange_juice: (
    <>
      <path d="M36 28h48l-6 77a6 6 0 0 1-6 5H48a6 6 0 0 1-6-5z" fill="#eef4fb" stroke="#8aa3c2" strokeWidth="3" strokeLinejoin="round" />
      <path d="M50 4 58 60" stroke="#2563eb" strokeWidth="5" strokeLinecap="round" />
      <path d="M39 42h42l-4.9 62a4 4 0 0 1-4 3.5H47.9a4 4 0 0 1-4-3.5z" fill="#fb923c" />
      <circle cx="52" cy="62" r="2.5" fill="#fed7aa" /><circle cx="66" cy="78" r="3" fill="#fed7aa" /><circle cx="56" cy="92" r="2.2" fill="#fed7aa" />
      <circle cx="88" cy="30" r="16" fill="#f97316" />
      <circle cx="88" cy="30" r="12" fill="#fdba74" />
      <path d="M88 18v24M76 30h24M79.5 21.5l17 17M96.5 21.5l-17 17" stroke="#f97316" strokeWidth="2" strokeLinecap="round" />
    </>
  ),
  cheesecake: (
    <>
      <ellipse cx="60" cy="100" rx="50" ry="8" fill="#d7dfeb" />
      <path d="M18 56 92 38l12 16-74 20z" fill="#fff1bf" />
      <path d="M30 74l74-20v30l-74 16z" fill="#fde08a" />
      <path d="M18 56l12 18v26L18 82z" fill="#f3c95a" />
      <path d="M30 93l74-16v7l-74 16z" fill="#b7791f" />
      <path d="M18 75l12 18v7L18 82z" fill="#9a6418" />
      <path d="M62 36c7 0 10 4.5 9 10-1 6-5 9-9 10.5-4-1.5-8-4.5-9-10.5-1-5.5 2-10 9-10z" fill="#ef4444" />
      <path d="M56 37l6 3.5 6-3.5-1.5 6h-9z" fill="#16a34a" />
    </>
  ),
  croissant: (
    <>
      <path d="M12 82C8 52 32 28 60 28s52 24 48 54c-6-9-14-13-23-11-4-10-13-16-25-16s-21 6-25 16c-9-2-17 2-23 11z" fill="#e8a548" stroke="#b9722a" strokeWidth="3" strokeLinejoin="round" />
      <path d="M35 71c-3-14 3-28 11-39M60 55V28M85 71c3-14-3-28-11-39" fill="none" stroke="#b9722a" strokeWidth="3" strokeLinecap="round" />
      <path d="M24 60c3-9 8-15 14-20M52 36c2-1 4-1.5 6-1.5M70 36c5 2 9 5 13 10" fill="none" stroke="#f8d491" strokeWidth="3" strokeLinecap="round" />
    </>
  ),
  cookie: (
    <>
      <circle cx="60" cy="62" r="44" fill="#d9a05b" stroke="#b9772f" strokeWidth="3" />
      <circle cx="42" cy="46" r="6.5" fill="#5b3a1f" /><circle cx="70" cy="40" r="5.5" fill="#5b3a1f" />
      <circle cx="82" cy="62" r="6.5" fill="#5b3a1f" /><circle cx="56" cy="64" r="6" fill="#5b3a1f" />
      <circle cx="38" cy="74" r="5.5" fill="#5b3a1f" /><circle cx="66" cy="86" r="6.5" fill="#5b3a1f" />
      <circle cx="52" cy="30" r="2" fill="#f1cf9c" /><circle cx="86" cy="80" r="2" fill="#f1cf9c" /><circle cx="30" cy="58" r="2" fill="#f1cf9c" />
    </>
  ),
  done: (
    <>
      <path d="M30 14h60v92l-10-7-10 7-10-7-10 7-10-7-10 7z" fill="#fff" stroke="#8aa3c2" strokeWidth="3" strokeLinejoin="round" />
      <path d="M42 34h36M42 48h36" stroke="#b6c2d2" strokeWidth="4" strokeLinecap="round" />
      <circle cx="60" cy="74" r="14" fill="#16a34a" />
      <path d="m53 74 5 5 9-10" fill="none" stroke="#fff" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" />
    </>
  ),
  cancel: (
    <>
      <circle cx="60" cy="60" r="42" fill="#fff" stroke="#8aa3c2" strokeWidth="3" />
      <path d="M40 52h30a14 14 0 0 1 0 28H52" fill="none" stroke="#52647a" strokeWidth="6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="m50 40-12 12 12 12" fill="none" stroke="#52647a" strokeWidth="6" strokeLinecap="round" strokeLinejoin="round" />
    </>
  ),
});

/** 그림이 있는 이름표들 (시험용). */
export const KIOSK_ART_KEYS = Object.freeze(Object.keys(ART));

/**
 * 메뉴 그림 하나.
 * @param {{name: string, size?: number, label?: string, className?: string}} props
 *   name은 menu.json의 key, label이 있으면 그림 이름(읽어 주기용)으로 쓰고 없으면 꾸밈 그림으로 둔다.
 * @returns {JSX.Element|null}
 */
export default function KioskArt({ name, size = 96, label = '', className = '' }) {
  const art = ART[name];
  if (!art) return null;
  const a11y = label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': true };
  return (
    <svg className={`kiosk-art ${className}`.trim()} width={size} height={size} viewBox="0 0 120 120" data-art={name} {...a11y}>
      {art}
    </svg>
  );
}
