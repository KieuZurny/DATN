/**
 * Collapsible Section for Level 2 (Advanced Options) and Level 3 (Technical Details)
 * (`Web/frontend/src/components/CollapsibleSection.tsx`).
 */

import React, { useState } from 'react';

interface CollapsibleSectionProps {
  title: string;
  subtitle?: string;
  defaultOpen?: boolean;
  copyText?: string;
  downloadName?: string;
  variant?: 'advanced' | 'technical';
  children: React.ReactNode;
}

export const CollapsibleSection: React.FC<CollapsibleSectionProps> = ({
  title,
  subtitle,
  defaultOpen = false,
  copyText,
  downloadName,
  variant = 'advanced',
  children,
}) => {
  const [open, setOpen] = useState<boolean>(defaultOpen);
  const [copied, setCopied] = useState<boolean>(false);

  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!copyText) return;
    try {
      await navigator.clipboard.writeText(copyText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore
    }
  };

  const handleDownload = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!copyText || !downloadName) return;
    const blob = new Blob([copyText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = downloadName;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      style={{
        border: '1px solid #e2e8f0',
        borderRadius: 8,
        background: variant === 'technical' ? '#f8fafc' : '#ffffff',
        marginTop: 12,
      }}
    >
      <div
        role="button"
        tabIndex={0}
        onClick={() => setOpen((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            setOpen((v) => !v);
          }
        }}
        style={{
          padding: '10px 14px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          cursor: 'pointer',
          userSelect: 'none',
          gap: 10,
        }}
      >
        <div>
          <div style={{ fontWeight: 600, fontSize: 13.5, color: '#1e293b' }}>
            {open ? '▾ ' : '▸ '}
            {title}
          </div>
          {subtitle && (
            <div style={{ fontSize: 12, color: '#64748b', marginTop: 2 }}>
              {subtitle}
            </div>
          )}
        </div>

        {open && (copyText || downloadName) && (
          <div style={{ display: 'flex', gap: 6 }} onClick={(e) => e.stopPropagation()}>
            {copyText && (
              <button type="button" className="btn btn-sm" onClick={handleCopy}>
                {copied ? 'Đã sao chép' : 'Sao chép'}
              </button>
            )}
            {copyText && downloadName && (
              <button type="button" className="btn btn-sm" onClick={handleDownload}>
                Tải tệp
              </button>
            )}
          </div>
        )}
      </div>

      {open && (
        <div
          style={{
            padding: '12px 14px',
            borderTop: '1px solid #e2e8f0',
          }}
        >
          {children}
        </div>
      )}
    </div>
  );
};
