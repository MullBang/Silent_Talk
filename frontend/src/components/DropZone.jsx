// DropZone.jsx — 드래그앤드롭 / 클릭 파일 선택 영역 (화면명세서 SCR-01 UI-01-02/03).
// Tailwind CSS만 사용.

import React, { useEffect, useRef, useState } from 'react';

const ALLOWED_EXT = ['.mp4', '.avi', '.mov', '.webm'];

/** 확장자 허용 여부. */
function hasAllowedExt(name) {
  const lower = (name || '').toLowerCase();
  return ALLOWED_EXT.some((ext) => lower.endsWith(ext));
}

/** 바이트 → "N.N MB". */
function formatSize(bytes) {
  return `${(bytes / 1024 / 1024).toFixed(1)}MB`;
}

/** 초 → "HH:MM:SS". */
function formatDuration(sec) {
  if (!Number.isFinite(sec)) return '--:--:--';
  const s = Math.floor(sec % 60);
  const m = Math.floor((sec / 60) % 60);
  const h = Math.floor(sec / 3600);
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(h)}:${pad(m)}:${pad(s)}`;
}

/**
 * 영상 파일 드롭존.
 *
 * @param {object} props
 * @param {File|null} props.file - 현재 선택된 파일.
 * @param {(file: File|null) => void} props.onFileSelect - 파일 선택 콜백.
 * @param {boolean} [props.disabled] - 비활성화(업로드/추론 중) 여부.
 * @returns {JSX.Element}
 */
export default function DropZone({ file, onFileSelect, disabled = false }) {
  const inputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);
  const [duration, setDuration] = useState(null);
  const [localError, setLocalError] = useState('');

  // 파일 길이(초) 메타데이터 추출
  useEffect(() => {
    if (!file) {
      setDuration(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.preload = 'metadata';
    video.onloadedmetadata = () => {
      setDuration(video.duration);
      URL.revokeObjectURL(url);
    };
    video.onerror = () => {
      setDuration(null);
      URL.revokeObjectURL(url);
    };
    video.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const pick = (f) => {
    if (!f) return;
    if (!hasAllowedExt(f.name)) {
      setLocalError('지원하지 않는 형식입니다. MP4 / AVI / MOV / WebM만 가능합니다.');
      return;
    }
    setLocalError('');
    onFileSelect(f);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (disabled) return;
    pick(e.dataTransfer.files?.[0]);
  };

  const handleClick = () => {
    if (!disabled) inputRef.current?.click();
  };

  const handleKeyDown = (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && !disabled) {
      e.preventDefault();
      inputRef.current?.click();
    }
  };

  const base =
    'flex min-h-[190px] flex-col items-center justify-center rounded-[16px] border-2 border-dashed px-6 py-9 text-center transition focus-visible:outline focus-visible:outline-[3px] focus-visible:outline-offset-4 focus-visible:outline-[#2563eb]';
  const stateCls = disabled
    ? 'cursor-not-allowed border-ward-line bg-ward-bg opacity-60'
    : dragOver
      ? 'cursor-pointer border-ward-blue bg-[#edf3ff]'
      : 'cursor-pointer border-[#b9c6d8] bg-[#f8fafd] hover:border-ward-blue hover:bg-[#edf3ff]';

  return (
    <div>
      <div
        role="button"
        tabIndex={0}
        aria-label="영상 파일 선택"
        aria-disabled={disabled}
        className={`${base} ${stateCls}`}
        onClick={handleClick}
        onKeyDown={handleKeyDown}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <svg className="mb-3 text-ward-blue" width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          {file ? (
            <><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" /><path d="M14 3v5h5" /><path d="m10 12 5 3-5 3z" /></>
          ) : (
            <><path d="M12 16V5M7.5 9.5 12 5l4.5 4.5" /><path d="M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16" /></>
          )}
        </svg>
        {file ? (
          <div className="min-w-0 max-w-full text-[15px] text-ward-muted">
            <p className="mb-1 break-all text-[18px] font-bold text-ward-ink">{file.name}</p>
            <p>
              크기: {formatSize(file.size)} &nbsp;|&nbsp; 길이: {formatDuration(duration)}
            </p>
            <p className="mt-2 text-[13px] font-bold text-ward-blue">다른 파일을 선택하려면 클릭하세요</p>
          </div>
        ) : (
          <div className="text-ward-muted">
            <p className="mb-1.5 text-[18px] font-bold text-ward-ink">파일을 드래그하거나 클릭하여 선택</p>
            <p className="text-[13px]">MP4 / AVI / MOV · 최대 500MB · 최대 3분 (WebM은 100MB·30초 미만)</p>
          </div>
        )}

        <input
          ref={inputRef}
          type="file"
          accept=".mp4,.avi,.mov,.webm,video/mp4,video/x-msvideo,video/quicktime,video/webm"
          className="hidden"
          onChange={(e) => pick(e.target.files?.[0])}
          disabled={disabled}
        />
      </div>

      {localError && (
        <p className="mt-2 text-[14px] font-bold text-[#991b1b]" role="alert">
          {localError}
        </p>
      )}
    </div>
  );
}
