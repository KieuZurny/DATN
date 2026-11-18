/**
 * Screen 6.1: Overview Dashboard (`Web/frontend/src/pages/OverviewPage.tsx`).
 * Refined per `Web/ofdm_cnn_ui_refinement_prompt.md`:
 * - Concise 1–2 sentence overview, friendly action buttons, accurate A/B/C descriptions without hex codes.
 * - Technical/environment details and advanced parameters placed in a collapsible section.
 */

import React from 'react';
import { CollapsibleSection } from '../components/CollapsibleSection';
import type {
  CapabilitiesResponse,
  DerivedParameters,
  OFDMConfigData,
  RunRecord,
} from '../types/api';
import {
  formatChannel,
  formatRunShortConfig,
  formatRunType,
  formatStatus,
} from '../utils/labels';

interface OverviewPageProps {
  capabilities: CapabilitiesResponse | null;
  activeConfig: OFDMConfigData;
  activeDerived: DerivedParameters;
  onNavigate: (tab: string) => void;
  onQuickAction: (action: 'single_frame' | 'test_suite' | 'dataset_demo') => Promise<void>;
  onOpenGlossary: (id?: string) => void;
  busyAction: string | null;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  capabilities,
  activeConfig,
  activeDerived,
  onNavigate,
  onQuickAction,
  onOpenGlossary,
  busyAction,
}) => {
  const latestTests = capabilities?.latest_test_suite_metrics || null;
  const recentRuns: RunRecord[] = capabilities?.recent_runs || [];
  const env = capabilities?.environment;

  return (
    <div>
      {/* Hero & 3 Primary Actions */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              Phòng thí nghiệm Hệ thống OFDM & Nhận dạng Điều chế
            </h2>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={busyAction !== null}
              onClick={() => onQuickAction('single_frame')}
            >
              {busyAction === 'single_frame' ? 'Đang chạy mô phỏng...' : 'Mô phỏng phát – thu'}
            </button>
            <button
              type="button"
              className="btn"
              disabled={busyAction !== null}
              onClick={() => onQuickAction('test_suite')}
            >
              {busyAction === 'test_suite' ? 'Đang kiểm chứng...' : 'Kiểm chứng thuật toán'}
            </button>
            <button
              type="button"
              className="btn"
              disabled={busyAction !== null}
              onClick={() => onQuickAction('dataset_demo')}
            >
              {busyAction === 'dataset_demo' ? 'Đang tạo dữ liệu...' : 'Tạo tập dữ liệu'}
            </button>
          </div>
        </div>

        {/* Basic Derived Numbers */}
        <div className="grid-4" style={{ marginTop: 10 }}>
          <div className="kpi-box">
            <div className="kpi-label">
              <span>Số sóng mang FFT (N_FFT)</span>
              <button
                type="button"
                className="help-chip"
                title="Xem giải thích biến đổi IFFT/FFT"
                onClick={() => onOpenGlossary('fft_ifft_axis')}
              >
                ?
              </button>
            </div>
            <div className="kpi-value">{activeConfig.nfft}</div>
          </div>

          <div className="kpi-box">
            <div className="kpi-label">
              <span>Tiền tố vòng (CP)</span>
              <button
                type="button"
                className="help-chip"
                title="Xem giải thích tiền tố vòng CP"
                onClick={() => onOpenGlossary('cyclic_prefix')}
              >
                ?
              </button>
            </div>
            <div className="kpi-value">{activeConfig.cp_length} mẫu</div>
          </div>

          <div className="kpi-box">
            <div className="kpi-label">
              <span>Cấu trúc khung thời gian</span>
              <button
                type="button"
                className="help-chip"
                title="Phân biệt ký hiệu điều chế, ký hiệu OFDM và mẫu thời gian"
                onClick={() => onOpenGlossary('symbol_vs_sample')}
              >
                ?
              </button>
            </div>
            <div className="kpi-value">{activeDerived.total_frame_samples} mẫu</div>
          </div>

          <div className="kpi-box">
            <div className="kpi-label">
              <span>Cửa sổ dữ liệu thu (L)</span>
              <button
                type="button"
                className="help-chip"
                title="Xem giải thích chuẩn hóa công suất"
                onClick={() => onOpenGlossary('rms_normalization')}
              >
                ?
              </button>
            </div>
            <div className="kpi-value">L = {activeDerived.payload_window_length}</div>
          </div>
        </div>
      </div>

      {/* TX -> Channel -> RX Flow & Accurate A/B/C Branch Descriptions */}
      <div className="card" style={{ marginTop: 16 }}>
        <div
          className="card-header"
          style={{
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'center',
            textAlign: 'center',
            position: 'relative',
            paddingBottom: 10,
          }}
        >
          <div>
            <h3 className="card-title" style={{ justifyContent: 'center' }}>
              Chuỗi Xử lý Tín hiệu & Ba Điểm Trích xuất Nhánh A / B / C
            </h3>
            <p className="card-subtitle" style={{ textAlign: 'center' }}>
              Mô hình hóa đường truyền vật lý từ nguồn phát qua kênh đến các điểm lấy dữ liệu đưa vào mạng CNN
            </p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            style={{ position: 'absolute', right: 0, top: 4 }}
            onClick={() => onOpenGlossary('branches_abc')}
          >
            Từ điển A / B / C
          </button>
        </div>

        {/* 5-Step Signal Processing Chain - Centered */}
        <div className="signal-chain">
          <div className="chain-step">
            <span className="chain-step-title">1. Khối phát (Tx)</span>
            <span className="chain-step-meta">Ánh xạ QAM → IFFT + Gắn CP</span>
          </div>
          <span className="chain-arrow">→</span>
          <div className="chain-step">
            <span className="chain-step-title">2. Kênh & Nhiễu</span>
            <span className="chain-step-meta">Kênh Rayleigh / AWGN</span>
          </div>
          <span className="chain-arrow">→</span>
          <div className="chain-step" style={{ borderTop: '3px solid #2563eb' }}>
            <span className="chain-step-title" style={{ color: '#2563eb' }}>3. Bỏ CP</span>
            <span className="chain-step-meta" style={{ fontWeight: 600 }}>Trích Nhánh A</span>
          </div>
          <span className="chain-arrow">→</span>
          <div className="chain-step" style={{ borderTop: '3px solid #ea580c' }}>
            <span className="chain-step-title" style={{ color: '#ea580c' }}>4. Biến đổi FFT</span>
            <span className="chain-step-meta" style={{ fontWeight: 600 }}>Trích Nhánh B</span>
          </div>
          <span className="chain-arrow">→</span>
          <div className="chain-step" style={{ borderTop: '3px solid #7c3aed' }}>
            <span className="chain-step-title" style={{ color: '#7c3aed' }}>5. Cân bằng ZF</span>
            <span className="chain-step-meta" style={{ fontWeight: 600 }}>Trích Nhánh C</span>
          </div>
        </div>

        {/* 3 Branch Cards - Centered & Non-redundant */}
        <div className="grid-3">
          <div
            className="card branch-card-A"
            style={{
              marginTop: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              textAlign: 'center',
              padding: '14px 16px',
            }}
          >
            <span className="branch-pill-A" style={{ marginBottom: 8 }}>
              Nhánh A — Miền thời gian (Sau bỏ CP)
            </span>
            <p style={{ fontSize: 13, color: '#334155', margin: 0, lineHeight: 1.5 }}>
              Tín hiệu mẫu thời gian sau khi loại bỏ tiền tố vòng CP. Quan sát dạng sóng I/Q, chịu ảnh hưởng trực tiếp của phân tán trễ và fading đa đường.
            </p>
          </div>

          <div
            className="card branch-card-B"
            style={{
              marginTop: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              textAlign: 'center',
              padding: '14px 16px',
            }}
          >
            <span className="branch-pill-B" style={{ marginBottom: 8 }}>
              Nhánh B — Miền tần số (Trước cân bằng)
            </span>
            <p style={{ fontSize: 13, color: '#334155', margin: 0, lineHeight: 1.5 }}>
              Ký hiệu ở miền tần số ngay sau phép biến đổi FFT. Chòm sao I/Q bị xoay pha và co giãn biên độ theo đáp ứng kênh truyền H(f).
            </p>
          </div>

          <div
            className="card branch-card-C"
            style={{
              marginTop: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              textAlign: 'center',
              padding: '14px 16px',
            }}
          >
            <span className="branch-pill-C" style={{ marginBottom: 8 }}>
              Nhánh C — Miền tần số (Sau cân bằng ZF)
            </span>
            <p style={{ fontSize: 13, color: '#334155', margin: 0, lineHeight: 1.5 }}>
              Ký hiệu ở miền tần số sau ước lượng kênh LS từ Preamble và cân bằng Zero-Forcing. Chòm sao điều chế được phục hồi gom cụm sắc nét.
            </p>
          </div>
        </div>
      </div>

      {/* System Status + Active Configuration + Latest Test Status */}
      <div className="grid-3" style={{ marginTop: 16 }}>
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Trạng thái Hệ thống</h3>
            <span className={`status-badge status-${capabilities?.status || 'online'}`}>
              {formatStatus(capabilities?.status || 'online')}
            </span>
          </div>
          <table className="data-table">
            <tbody>
              <tr>
                <td>Chức năng đang hoạt động</td>
                <td>Mô phỏng phát – thu, Quét SNR, Kiểm chứng thuật toán, Tạo tập dữ liệu, Nhận dạng CNN</td>
              </tr>
              <tr>
                <td>Phân hệ Nhận dạng CNN</td>
                <td>Đã tích hợp đầy đủ (Huấn luyện, Đánh giá, Máy thu mù)</td>
              </tr>
              <tr>
                <td>Tập dữ liệu đã đăng ký</td>
                <td className="mono">{capabilities?.datasets_count ?? 0} bộ dữ liệu</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Cấu hình Cơ bản Đang nạp</h3>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onNavigate('ofdm_lab')}
            >
              Mở Mô phỏng phát – thu
            </button>
          </div>
          <table className="data-table">
            <tbody>
              <tr>
                <td>Các mức điều chế</td>
                <td>{activeConfig.modulations.join(', ')}</td>
              </tr>
              <tr>
                <td>Mô hình kênh</td>
                <td>
                  {activeConfig.channel_types.map((c) => formatChannel(c)).join(', ')} ({activeConfig.num_taps} tap)
                </td>
              </tr>
              <tr>
                <td>Dự trữ chống nhiễu ISI</td>
                <td>
                  <span className={`status-badge ${activeDerived.isi_free ? 'status-pass' : 'status-warn'}`}>
                    {activeDerived.isi_free
                      ? `An toàn (dư ${activeDerived.cp_margin_samples} mẫu CP)`
                      : `Cảnh báo ISI (${activeDerived.cp_margin_samples} mẫu)`}
                  </span>
                </td>
              </tr>
              <tr>
                <td>Tỷ lệ chia Train / Val / Test</td>
                <td className="mono">
                  {(activeConfig.split_ratios.train * 100).toFixed(0)}% /{' '}
                  {(activeConfig.split_ratios.val * 100).toFixed(0)}% /{' '}
                  {(activeConfig.split_ratios.test * 100).toFixed(0)}%
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Trạng thái Kiểm chứng Gần nhất</h3>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onNavigate('test_suite')}
            >
              Mở Kiểm chứng thuật toán
            </button>
          </div>

          <div className="kpi-box">
            <div className="kpi-label">Kết quả kiểm chứng tự động</div>
            {latestTests === null ? (
              <div style={{ marginTop: 8 }}>
                <span className="status-badge status-neutral">Chưa chạy</span>
                <div className="kpi-sub" style={{ marginTop: 8 }}>
                  Chưa có lần chạy kiểm thử nào trong phiên lưu trữ hiện tại. Bấm nút "Chạy kiểm thử" ở đầu trang để xác minh hệ thống.
                </div>
              </div>
            ) : (
              <div style={{ marginTop: 8 }}>
                <span
                  className={`status-badge ${
                    latestTests.all_passed ? 'status-pass' : 'status-fail'
                  }`}
                >
                  {latestTests.all_passed ? 'Đạt toàn bộ' : 'Có bài lỗi'} ({latestTests.passed}/{latestTests.total} bài đạt)
                </span>
                <div className="kpi-sub" style={{ marginTop: 8 }}>
                  Thời gian chạy: <span className="mono">{latestTests.duration_sec}s</span> • Số bài lỗi:{' '}
                  <span className="mono">{latestTests.failed + latestTests.errors}</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Recent Runs Table */}
      <div className="card" style={{ marginTop: 16 }}>
        <div className="card-header">
          <h3 className="card-title">Các Lần Chạy Gần đây</h3>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onNavigate('history')}
          >
            Xem toàn bộ & So sánh
          </button>
        </div>
        {recentRuns.length === 0 ? (
          <div style={{ color: '#64748b', fontSize: 13.5, padding: '12px 0' }}>
            Chưa có lần chạy nào. Hãy bấm "Chạy mô phỏng" ở đầu trang để bắt đầu.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Thời gian</th>
                  <th>Loại thí nghiệm</th>
                  <th>Cấu hình rút gọn</th>
                  <th>Tiêu đề</th>
                  <th>Trạng thái</th>
                </tr>
              </thead>
              <tbody>
                {recentRuns.slice(0, 6).map((r) => (
                  <tr key={r.run_id}>
                    <td className="mono">{new Date(r.created_at).toLocaleString('vi-VN')}</td>
                    <td>{formatRunType(r.run_type)}</td>
                    <td>{formatRunShortConfig(r)}</td>
                    <td>{r.title}</td>
                    <td>
                      <span className={`status-badge status-${r.status}`}>
                        {formatStatus(r.status)}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Collapsible Level 2 & Level 3 Technical / Environment Details */}
      <CollapsibleSection
        title="Thông tin kỹ thuật & Tham số nâng cao"
        subtitle="Hạt giống ngẫu nhiên, hệ số ổn định cân bằng/chuẩn hóa và phiên bản môi trường thực thi"
        variant="technical"
      >
        <div className="grid-2">
          <table className="data-table">
            <thead>
              <tr>
                <th colSpan={2}>Tham số nâng cao đang áp dụng</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Chuẩn biến đổi FFT</td>
                <td className="mono">{activeConfig.fft_norm}</td>
              </tr>
              <tr>
                <td>Hạt giống ngẫu nhiên (seed)</td>
                <td className="mono">{activeConfig.seed}</td>
              </tr>
              <tr>
                <td>Hạt giống ký hiệu dẫn đường</td>
                <td className="mono">{activeConfig.preamble_seed}</td>
              </tr>
              <tr>
                <td>Hệ số ổn định cân bằng (zf_epsilon)</td>
                <td className="mono">{activeConfig.zf_epsilon.toExponential(1)}</td>
              </tr>
              <tr>
                <td>Hệ số ổn định chuẩn hóa (norm_epsilon)</td>
                <td className="mono">{activeConfig.norm_epsilon.toExponential(1)}</td>
              </tr>
            </tbody>
          </table>

          <table className="data-table">
            <thead>
              <tr>
                <th colSpan={2}>Môi trường máy chủ</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Phiên bản Python / NumPy</td>
                <td className="mono">
                  {env ? `${env.python_version} / ${env.numpy_version}` : '—'}
                </td>
              </tr>
              <tr>
                <td>FastAPI / Pydantic</td>
                <td className="mono">
                  {env ? `${env.fastapi_version} / ${env.pydantic_version}` : '—'}
                </td>
              </tr>
              <tr>
                <td>PyTorch Runtime</td>
                <td className="mono">{env?.torch_version || 'Chưa cài đặt'}</td>
              </tr>
              <tr>
                <td>Phiên bản mã nguồn</td>
                <td className="mono" style={{ fontSize: 12 }}>
                  {env?.code_version || env?.git_commit || '—'}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </CollapsibleSection>
    </div>
  );
};
