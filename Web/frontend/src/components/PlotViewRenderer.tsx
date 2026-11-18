/**
 * Reusable Plotly.js scientific chart wrapper (`Web/frontend/src/components/PlotViewRenderer.tsx`).
 *
 * Implements:
 * - True 1:1 geometric aspect ratio for I/Q constellations via `yaxis: { scaleanchor: 'x', scaleratio: 1 }`.
 * - Out-of-bounds point detection when `fixedRange` is locked (never silently clips points without notice).
 * - Compact "Xuất biểu đồ" dropdown for PNG and SVG export.
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';

export interface PlotViewProps {
  title?: string;
  subtitle?: string;
  data: any[];
  layout?: Record<string, any>;
  height?: number;
  equalAspect?: boolean;
  fixedRange?: [number, number] | null;
  exportFilename?: string;
}

export const PlotView: React.FC<PlotViewProps> = ({
  title,
  subtitle,
  data,
  layout = {},
  height = 330,
  equalAspect = false,
  fixedRange = null,
  exportFilename = 'ofdm_lab_plot',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [menuOpen, setMenuOpen] = useState<boolean>(false);

  // Detect if any data points fall outside fixedRange so we never clip silently
  const clippedCount = useMemo(() => {
    if (!fixedRange) return 0;
    const [low, high] = fixedRange;
    let count = 0;
    for (const trace of data || []) {
      const xs: any[] = Array.isArray(trace.x) ? trace.x : [];
      const ys: any[] = Array.isArray(trace.y) ? trace.y : [];
      const n = Math.min(xs.length, ys.length);
      for (let i = 0; i < n; i++) {
        const xv = Number(xs[i]);
        const yv = Number(ys[i]);
        if (
          Number.isFinite(xv) &&
          Number.isFinite(yv) &&
          (xv < low || xv > high || yv < low || yv > high)
        ) {
          count += 1;
        }
      }
    }
    return count;
  }, [data, fixedRange]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const baseXAxis: Record<string, any> = {
      zeroline: true,
      zerolinecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
      linecolor: '#cbd5e1',
      mirror: true,
      tickfont: { family: 'JetBrains Mono, Consolas, monospace', size: 11.5, color: '#334155' },
      titlefont: { size: 12.5, color: '#0f172a' },
      ...(layout.xaxis || {}),
    };

    const baseYAxis: Record<string, any> = {
      zeroline: true,
      zerolinecolor: '#cbd5e1',
      gridcolor: '#f1f5f9',
      linecolor: '#cbd5e1',
      mirror: true,
      tickfont: { family: 'JetBrains Mono, Consolas, monospace', size: 11.5, color: '#334155' },
      titlefont: { size: 12.5, color: '#0f172a' },
      ...(layout.yaxis || {}),
    };

    if (equalAspect) {
      baseYAxis.scaleanchor = 'x';
      baseYAxis.scaleratio = 1;
      baseXAxis.constrain = 'domain';
      baseYAxis.constrain = 'domain';
    }

    if (fixedRange) {
      baseXAxis.range = fixedRange;
      baseYAxis.range = fixedRange;
    }

    const mergedLayout: Record<string, any> = {
      autosize: true,
      height,
      margin: { l: 54, r: 20, t: 24, b: 46, ...(layout.margin || {}) },
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#ffffff',
      font: {
        family: 'Inter, Segoe UI, system-ui, sans-serif',
        size: 12.5,
        color: '#0f172a',
      },
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.02,
        xanchor: 'right',
        x: 1,
        font: { size: 11.5 },
        ...(layout.legend || {}),
      },
      hovermode: 'closest',
      ...layout,
      xaxis: baseXAxis,
      yaxis: baseYAxis,
    };

    const config: Record<string, any> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      toImageButtonOptions: {
        format: 'png',
        filename: exportFilename,
        height: Math.max(height, 520),
        width: equalAspect ? Math.max(height, 520) : 880,
        scale: 2,
      },
    };

    Plotly.react(el, data, mergedLayout, config);

    const handleResize = () => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
    };
  }, [data, layout, height, equalAspect, fixedRange, exportFilename]);

  useEffect(() => {
    return () => {
      if (containerRef.current) {
        Plotly.purge(containerRef.current);
      }
    };
  }, []);

  const handleDownload = async (format: 'png' | 'svg') => {
    setMenuOpen(false);
    if (!containerRef.current) return;
    try {
      await Plotly.downloadImage(containerRef.current, {
        format,
        filename: exportFilename,
        width: equalAspect ? 640 : 960,
        height: 640,
      });
    } catch (err) {
      console.error('Export plot error:', err);
    }
  };

  return (
    <div style={{ border: '1px solid #e2e8f0', borderRadius: 8, background: '#fff', padding: 12 }}>
      {(title || subtitle) && (
        <div
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            justifyContent: 'space-between',
            marginBottom: 8,
            gap: 10,
            flexWrap: 'wrap',
          }}
        >
          <div>
            {title && (
              <div style={{ fontWeight: 700, fontSize: 14, color: '#0f172a' }}>{title}</div>
            )}
            {subtitle && (
              <div style={{ fontSize: 12.5, color: '#475569', marginTop: 2 }}>{subtitle}</div>
            )}
          </div>
          <div style={{ position: 'relative' }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setMenuOpen((v) => !v)}
            >
              Xuất biểu đồ ▾
            </button>
            {menuOpen && (
              <div
                style={{
                  position: 'absolute',
                  right: 0,
                  top: 'calc(100% + 4px)',
                  background: '#ffffff',
                  border: '1px solid #cbd5e1',
                  borderRadius: 6,
                  boxShadow: '0 6px 16px rgba(15, 23, 42, 0.12)',
                  padding: 4,
                  zIndex: 40,
                  minWidth: 150,
                }}
              >
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ width: '100%', justifyContent: 'flex-start', border: 'none' }}
                  onClick={() => handleDownload('png')}
                >
                  Tải ảnh PNG
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ width: '100%', justifyContent: 'flex-start', border: 'none', marginTop: 2 }}
                  onClick={() => handleDownload('svg')}
                >
                  Tải vector SVG
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {clippedCount > 0 && fixedRange && (
        <div
          style={{
            fontSize: 12,
            color: '#92400e',
            background: '#fffbeb',
            border: '1px solid #fde68a',
            borderRadius: 6,
            padding: '5px 10px',
            marginBottom: 8,
          }}
        >
          Lưu ý: Có <strong>{clippedCount}</strong> điểm nằm ngoài giới hạn trục đang khóa [{fixedRange[0]}, {fixedRange[1]}]. Tắt tùy chọn "Cùng giới hạn trục" hoặc dùng thanh công cụ thu phóng trên đồ thị để xem toàn bộ.
        </div>
      )}

      <div ref={containerRef} style={{ width: '100%', minHeight: height }} />
    </div>
  );
};
