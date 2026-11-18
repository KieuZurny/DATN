/**
 * Screen 3: Automated Verification Suite (`Web/frontend/src/pages/TestSuitePage.tsx`).
 *
 * Implements Section 4 (Bộ kiểm thử):
 * - Displays test groups by verification purpose (`g.name`, `g.description`).
 * - Primary table shows human-readable Vietnamese test titles (`tc.title`), condition, status, and duration.
 * - Python test function names (`tc.name`, `tc.classname`), tolerance expressions, and raw execution logs
 *   are available per-row or inside the collapsible Level 3 technical section.
 * - Top actions: "Chạy kiểm thử" and unified "Xuất kết quả" menu.
 */

import React, { useState } from 'react';
import { apiClient } from '../api/client';
import { CollapsibleSection } from '../components/CollapsibleSection';
import { ExportMenu } from '../components/ExportMenu';
import type { RunRecord, TestCaseResult, TestGroupMetadata } from '../types/api';
import { formatStatus, getStatusBadgeClass } from '../utils/labels';

interface TestSuitePageProps {
  testGroups: TestGroupMetadata[];
  latestTestRun: RunRecord | null;
  onRunCompleted: (run: RunRecord) => void;
}

export const TestSuitePage: React.FC<TestSuitePageProps> = ({
  testGroups,
  latestTestRun,
  onRunCompleted,
}) => {
  const [selectedGroup, setSelectedGroup] = useState<string>('all');
  const [runningGroup, setRunningGroup] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedRows, setExpandedRows] = useState<Record<number, boolean>>({});

  const handleRunGroup = async (groupId: string) => {
    setSelectedGroup(groupId);
    setRunningGroup(groupId);
    setError(null);
    try {
      const { run } = await apiClient.createJob(
        'test_suite',
        { group_id: groupId },
        true
      );
      onRunCompleted(run);
    } catch (err: any) {
      setError(err.message || 'Lỗi khi thực thi bộ kiểm thử.');
    } finally {
      setRunningGroup(null);
    }
  };

  const toggleRow = (idx: number) => {
    setExpandedRows((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  const summary = latestTestRun?.summary || null;
  const cases: TestCaseResult[] = summary?.cases || [];
  const selectedGroupMeta = testGroups.find((g) => g.group_id === selectedGroup);

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Kiểm chứng thuật toán & Tính đúng đắn hệ thống OFDM</h2>
            <p className="card-subtitle">
              Xác thực giải tích toán học và tính  vật lý 
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={runningGroup !== null}
              onClick={() => handleRunGroup(selectedGroup)}
            >
              {runningGroup
                ? 'Đang kiểm chứng thuật toán...'
                : `Chạy kiểm chứng${selectedGroupMeta ? ` (${selectedGroupMeta.name})` : ''}`}
            </button>
            {latestTestRun && (
              <ExportMenu
                artifacts={latestTestRun.artifacts || []}
                label="Xuất kết quả"
              />
            )}
          </div>
        </div>

        {/* Test Group Cards */}
        <div className="grid-4">
          {testGroups.map((g) => {
            const isSelected = selectedGroup === g.group_id;
            const isRunningThis = runningGroup === g.group_id;
            return (
              <div
                key={g.group_id}
                onClick={() => setSelectedGroup(g.group_id)}
                style={{
                  border: isSelected ? '2px solid #1d4ed8' : '1px solid #cbd5e1',
                  borderRadius: 8,
                  padding: 14,
                  background: isSelected ? '#eff6ff' : '#ffffff',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                  cursor: 'pointer',
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: 15, color: '#0f172a' }}>
                    {g.name}
                  </div>
                  <div style={{ fontSize: 13.5, color: '#475569', marginTop: 6 }}>
                    {g.description}
                  </div>
                </div>
                <div
                  style={{
                    marginTop: 12,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                  }}
                >
                  <span style={{ fontSize: 12.5, color: '#64748b' }}>
                    {isSelected ? 'Đang chọn' : 'Nhấn để chọn'}
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={runningGroup !== null}
                    onClick={(e) => {
                      e.stopPropagation();
                      handleRunGroup(g.group_id);
                    }}
                  >
                    {isRunningThis ? 'Đang chạy...' : 'Chạy nhóm này'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {error && (
        <div className="banner banner-error" style={{ marginTop: 14 }}>
          <span>{error}</span>
        </div>
      )}

      {/* Results Table */}
      <div className="card" style={{ marginTop: 16 }}>
        <div className="card-header">
          <div>
            <h3 className="card-title">
              Kết quả kiểm thử {summary?.group_name ? `— ${summary.group_name}` : ''}
            </h3>
            <p className="card-subtitle">
              {latestTestRun
                ? `Thực hiện lúc: ${new Date(latestTestRun.created_at).toLocaleString('vi-VN')}`
                : 'Chưa chạy kiểm thử trong phiên làm việc hiện tại'}
            </p>
          </div>
        </div>

        {!summary ? (
          <div style={{ padding: '28px 14px', textAlign: 'center', color: '#475569' }}>
            Trạng thái hiện tại: <span className="status-badge status-neutral">Chưa chạy</span>. Hãy nhấn nút{' '}
            <strong>"Chạy kiểm thử"</strong> phía trên để kiểm tra toàn bộ hệ thống.
          </div>
        ) : (
          <div>
            {/* Summary Metrics Strip */}
            <div className="grid-4" style={{ marginBottom: 16 }}>
              <div className="kpi-box">
                <div className="kpi-label">Trạng thái chung</div>
                <div style={{ marginTop: 6 }}>
                  <span
                    className={`status-badge ${
                      summary.all_passed ? 'status-pass' : 'status-fail'
                    }`}
                  >
                    {summary.all_passed ? 'Đạt tất cả' : 'Có bài không đạt'}
                  </span>
                </div>
                <div className="kpi-sub">
                  {summary.all_passed
                    ? 'Tất cả điều kiện vật lý đều thỏa mãn'
                    : 'Xem chi tiết bài lỗi bên dưới'}
                </div>
              </div>

              <div className="kpi-box">
                <div className="kpi-label">Số bài đạt / Tổng số</div>
                <div className="kpi-value">
                  {summary.passed} / {summary.total}
                </div>
                <div className="kpi-sub">Đã bỏ qua: {summary.skipped || 0}</div>
              </div>

              <div className="kpi-box">
                <div className="kpi-label">Số bài không đạt</div>
                <div className="kpi-value">
                  {(summary.failed || 0) + (summary.errors || 0)}
                </div>
                <div className="kpi-sub">
                  Thất bại: {summary.failed || 0} • Lỗi thực thi: {summary.errors || 0}
                </div>
              </div>

              <div className="kpi-box">
                <div className="kpi-label">Tổng thời gian chạy</div>
                <div className="kpi-value">{Number(summary.duration_sec || 0).toFixed(2)}s</div>
                <div className="kpi-sub">Thực thi tự động toàn bộ bài kiểm thử</div>
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Trạng thái</th>
                    <th>Bài kiểm thử</th>
                    <th>Điều kiện kiểm tra</th>
                    <th>Thời gian</th>
                    <th>Chi tiết</th>
                  </tr>
                </thead>
                <tbody>
                  {cases.map((tc, idx) => {
                    const isFailed = tc.status === 'failed' || tc.status === 'error';
                    const isExpanded = Boolean(expandedRows[idx]) || isFailed;
                    const durationVal = Number(
                      tc.duration_sec ?? tc.time_sec ?? 0
                    );
                    const errDetail = tc.error_detail ?? tc.failure_detail ?? null;
                    return (
                      <React.Fragment key={`${tc.classname}.${tc.name}.${idx}`}>
                        <tr>
                          <td>
                            <span className={`status-badge ${getStatusBadgeClass(tc.status)}`}>
                              {formatStatus(tc.status)}
                            </span>
                          </td>
                          <td style={{ fontWeight: 600 }}>
                            {tc.title || tc.name}
                          </td>
                          <td>{tc.condition}</td>
                          <td className="mono">{durationVal.toFixed(4)}s</td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => toggleRow(idx)}
                            >
                              {isExpanded ? 'Ẩn chi tiết' : 'Chi tiết kỹ thuật'}
                            </button>
                          </td>
                        </tr>
                        {isExpanded && (
                          <tr>
                            <td colSpan={5} style={{ background: isFailed ? '#fef2f2' : '#f8fafc' }}>
                              <div style={{ fontSize: 13, display: 'grid', gap: 4 }}>
                                <div>
                                  <strong>Hàm kiểm thử:</strong>{' '}
                                  <code className="mono">{tc.name}</code> ({tc.classname})
                                </div>
                                <div>
                                  <strong>Ngưỡng kiểm định:</strong>{' '}
                                  <code className="mono">{tc.tolerance}</code>
                                </div>
                                {errDetail && (
                                  <pre
                                    className="mono"
                                    style={{
                                      margin: '6px 0 0',
                                      padding: 10,
                                      background: '#fff1f2',
                                      border: '1px solid #fecdd3',
                                      borderRadius: 6,
                                      fontSize: 12,
                                      color: '#991b1b',
                                      whiteSpace: 'pre-wrap',
                                    }}
                                  >
                                    {errDetail}
                                  </pre>
                                )}
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Level 3: Technical Details & Raw Log */}
            <CollapsibleSection
              title="Thông tin kỹ thuật & Nhật ký kiểm thử"
              subtitle="Nhật ký đầu ra, mã định danh lần chạy và danh sách tệp kiểm thử"
              variant="technical"
              copyText={summary.stdout_log || latestTestRun?.logs_text || ''}
              downloadName={`test_suite_${latestTestRun?.run_id || 'log'}.txt`}
            >
              <div style={{ fontSize: 13, marginBottom: 10, display: 'grid', gap: 4 }}>
                <div>
                  <strong>Mã lần chạy:</strong>{' '}
                  <code className="mono">{latestTestRun?.run_id}</code>
                </div>
                <div>
                  <strong>Mã nhóm kiểm thử:</strong>{' '}
                  <code className="mono">{summary.group_id}</code> •{' '}
                  <strong>Mã thoát tiến trình:</strong>{' '}
                  <code className="mono">{summary.exit_code}</code>
                </div>
              </div>
              <pre
                className="mono"
                style={{
                  background: '#0f172a',
                  color: '#e2e8f0',
                  padding: 12,
                  borderRadius: 6,
                  fontSize: 12,
                  maxHeight: 280,
                  overflowY: 'auto',
                  margin: 0,
                }}
              >
                {summary.stdout_log || latestTestRun?.logs_text || 'Không có nhật ký đầu ra.'}
              </pre>
            </CollapsibleSection>
          </div>
        )}
      </div>
    </div>
  );
};
