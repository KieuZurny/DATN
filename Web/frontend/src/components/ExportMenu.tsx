/**
 * Unified Artifact Export Menu (`Web/frontend/src/components/ExportMenu.tsx`).
 * Groups multiple output formats (.json, .csv, .npz, .png, .svg, .xml) under a single "Xuất kết quả" dropdown.
 */

import React, { useEffect, useRef, useState } from 'react';
import { apiClient } from '../api/client';
import type { ArtifactRecord } from '../types/api';
import { ARTIFACT_KIND_LABELS, formatBytes } from '../utils/labels';

interface ExportMenuProps {
  artifacts?: ArtifactRecord[];
  label?: string;
}

export const ExportMenu: React.FC<ExportMenuProps> = ({
  artifacts = [],
  label = 'Xuất kết quả',
}) => {
  const [open, setOpen] = useState<boolean>(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  if (!artifacts || artifacts.length === 0) {
    return null;
  }

  return (
    <div ref={wrapRef} style={{ position: 'relative', display: 'inline-block' }}>
      <button
        type="button"
        className="btn btn-sm"
        onClick={() => setOpen((v) => !v)}
      >
        {label} ({artifacts.length}) ▾
      </button>

      {open && (
        <div
          style={{
            position: 'absolute',
            right: 0,
            top: 'calc(100% + 4px)',
            minWidth: 240,
            background: '#ffffff',
            border: '1px solid #cbd5e1',
            borderRadius: 8,
            boxShadow: '0 8px 24px rgba(15, 23, 42, 0.12)',
            padding: 6,
            zIndex: 50,
          }}
        >
          {artifacts.map((art) => {
            const friendlyKind =
              ARTIFACT_KIND_LABELS[art.kind] || `Tệp kết quả (.${art.kind})`;
            return (
              <a
                key={art.artifact_id}
                href={apiClient.getArtifactDownloadUrl(art.artifact_id)}
                download={art.name}
                onClick={() => setOpen(false)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  padding: '7px 10px',
                  borderRadius: 6,
                  color: '#0f172a',
                  textDecoration: 'none',
                  fontSize: 13,
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = '#f1f5f9';
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.background = 'transparent';
                }}
              >
                <span>{friendlyKind}</span>
                <span className="mono" style={{ fontSize: 11.5, color: '#64748b' }}>
                  {formatBytes(art.size_bytes)}
                </span>
              </a>
            );
          })}
        </div>
      )}
    </div>
  );
};
