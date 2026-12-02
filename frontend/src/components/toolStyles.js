// toolStyles.js — 업로드·녹화·결과 화면이 함께 쓰는 Tailwind 클래스 묶음 (병실 화면과 같은 모양: 흰 카드·남색 글자·파란 버튼).
// 색 이름(ward-*)은 tailwind.config.js에 있다.

/** 흰 카드. */
export const CARD = 'rounded-[20px] border border-ward-line bg-white p-5 shadow-[0_7px_24px_rgba(22,52,81,0.04)] sm:p-6';
/** 큰 주 버튼 (파랑). */
export const BTN_PRIMARY = 'inline-flex min-h-[52px] items-center justify-center gap-2 rounded-[11px] border border-ward-blue bg-ward-blue px-6 text-[17px] font-bold text-white transition hover:bg-ward-blueDark disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:bg-ward-blue';
/** 보조 버튼 (흰 바탕). */
export const BTN_SECONDARY = 'inline-flex min-h-[42px] items-center justify-center gap-2 rounded-[10px] border border-[#ced8e5] bg-white px-4 text-[14px] font-bold text-[#183c65] transition hover:bg-[#eef3f9] disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:bg-white';
/** 회색 안내 띠. */
export const NOTE = 'rounded-[10px] bg-ward-soft px-4 py-3 text-[14px] leading-relaxed text-[#40536d]';
/** 노란 주의 띠 (다시 시도·품질 경고). */
export const NOTE_WARN = 'rounded-[10px] bg-[#fff3cc] px-4 py-3 text-[14px] leading-relaxed text-[#70410a]';
/** 화면 제목과 그 아래 설명. */
export const PAGE_TITLE = 'text-[28px] font-extrabold leading-tight tracking-[-0.035em] text-ward-ink sm:text-[32px]';
export const PAGE_LEAD = 'mt-1.5 text-[15px] leading-relaxed text-ward-muted';
/** 초록 안내 띠 (준비 완료·촬영 끝). */
export const NOTE_OK = 'rounded-[10px] border border-[#b7dfc5] bg-[#eef8f1] px-4 py-3 text-[14px] leading-relaxed text-[#14532d]';
/** 글자 입력칸·선택 상자. */
export const INPUT = 'min-h-[42px] rounded-[10px] border border-[#ced8e5] bg-white px-3 text-[15px] text-ward-ink disabled:cursor-not-allowed disabled:bg-ward-bg disabled:opacity-70';
/** 녹화 정지 버튼 (빨강): 주 버튼과 크기는 같고 색만 다르다. */
export const BTN_STOP = 'inline-flex min-h-[52px] items-center justify-center gap-2 rounded-[11px] border border-[#991b1b] bg-[#991b1b] px-6 text-[17px] font-bold text-white transition hover:bg-[#7f1d1d] disabled:cursor-not-allowed disabled:opacity-60';
