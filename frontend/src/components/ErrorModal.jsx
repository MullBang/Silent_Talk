// ErrorModal.jsx — 시연장 장애 대응 모달 (설계문서 14.4절).
// Tailwind CSS만 사용. 외부 UI 라이브러리 미사용.

import React from 'react';

/** 장애 유형별 안내 메시지. */
const TYPE_MESSAGES = {
  PERMISSION_DENIED: '웹캠 접근 권한이 필요합니다',
  HTTPS_ERROR: 'HTTPS 또는 localhost 환경에서만 웹캠을 사용할 수 있습니다',
  DEVICE_ERROR: '카메라 장치 및 브라우저 미디어 권한을 확인해 주세요',
};

/**
 * 에러/장애 안내 모달.
 *
 * @param {object} props
 * @param {('PERMISSION_DENIED'|'HTTPS_ERROR'|'DEVICE_ERROR'|'UPLOAD_ERROR')} props.type - 장애 유형.
 * @param {string} [props.message] - UPLOAD_ERROR일 때 직접 표시할 메시지.
 * @param {() => void} [props.onRetry] - 재시도 콜백 (있으면 재시도 버튼 노출).
 * @param {() => void} props.onClose - 닫기 콜백.
 * @returns {JSX.Element}
 */
export default function ErrorModal({ type, message, onRetry, onClose }) {
  const text = message || TYPE_MESSAGES[type] ||
    (type === 'UPLOAD_ERROR' ? '업로드 중 오류가 발생했습니다.' : '오류가 발생했습니다.');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#0f1e33]/55 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="error-modal-title"
    >
      <div className="w-full max-w-md rounded-[20px] border border-ward-line bg-white p-6 text-ward-ink shadow-[0_18px_50px_rgba(15,30,51,0.28)]" style={{ wordBreak: 'keep-all' }}>
        {/* 헤더 + 닫기 */}
        <div className="mb-4 flex items-start justify-between">
          <h2
            id="error-modal-title"
            className="flex items-center gap-2 text-[20px] font-extrabold text-[#991b1b]"
          >
            <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M12 3 2 20.5h20L12 3Z" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" />
              <path d="M12 9.5v5" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
              <circle cx="12" cy="17.6" r="1.4" fill="currentColor" />
            </svg>
            오류
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="닫기"
            className="rounded-[8px] px-2 py-1 text-[16px] text-ward-muted transition hover:bg-ward-soft hover:text-ward-ink"
          >
            ✕
          </button>
        </div>

        {/* 메시지 */}
        <p className="mb-6 text-[16px] leading-relaxed text-ward-ink">{text}</p>

        {/* 액션 버튼 */}
        <div className="flex justify-end gap-2">
          {typeof onRetry === 'function' && (
            <button
              type="button"
              onClick={onRetry}
              aria-label="재시도"
              className="min-h-[44px] rounded-[10px] border border-ward-blue bg-ward-blue px-5 text-[15px] font-bold text-white transition hover:bg-ward-blueDark"
            >
              재시도
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="닫기"
            className="min-h-[44px] rounded-[10px] border border-[#ced8e5] bg-white px-5 text-[15px] font-bold text-[#183c65] transition hover:bg-[#eef3f9]"
          >
            닫기
          </button>
        </div>
      </div>
    </div>
  );
}
