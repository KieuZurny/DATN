/**
 * Root Application Shell (`Web/frontend/src/App.tsx`).
 * Implements the 6 top-level Vietnamese navigation screens:
 * 1. Tổng quan
 * 2. Phòng thí nghiệm OFDM
 * 3. Bộ kiểm thử
 * 4. Dữ liệu
 * 5. CNN
 * 6. Lịch sử & so sánh
 */

import React, { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { apiClient } from './api/client';
import { ErrorBoundary } from './components/ErrorBoundary';
import { GlossaryDrawer } from './components/GlossaryDrawer';
import { OverviewPage } from './pages/OverviewPage';
import type {
  CapabilitiesResponse,
  DatasetRecord,
  DerivedParameters,
  OFDMConfigData,
  RunRecord,
} from './types/api';

const CnnPage = lazy(() =>
  import('./pages/CnnPage').then((module) => ({ default: module.CnnPage }))
);
const DatasetPage = lazy(() =>
  import('./pages/DatasetPage').then((module) => ({ default: module.DatasetPage }))
);
const HistoryComparePage = lazy(() =>
  import('./pages/HistoryComparePage').then((module) => ({ default: module.HistoryComparePage }))
);
const OfdmLabPage = lazy(() =>
  import('./pages/OfdmLabPage').then((module) => ({ default: module.OfdmLabPage }))
);
const TestSuitePage = lazy(() =>
  import('./pages/TestSuitePage').then((module) => ({ default: module.TestSuitePage }))
);

const DEFAULT_CONFIG: OFDMConfigData = {
  schema_version: '1.0.0',
  description: 'Baseline simplified OFDM configuration for modulation recognition',
  modulations: ['QPSK', '16QAM', '64QAM'],
  nfft: 64,
  cp_length: 16,
  num_payload_symbols: 2,
  preamble_type: 'bpsk_fixed',
  preamble_seed: 42,
  fft_norm: 'ortho',
  channel_types: ['awgn', 'rayleigh'],
  num_taps: 8,
  pdp: 'uniform',
  snr_db_range: [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
  demo_snr_db: [0.0, 10.0, 20.0],
  zf_epsilon: 1e-6,
  norm_epsilon: 1e-12,
  seed: 2026,
  split_ratios: { train: 0.7, val: 0.15, test: 0.15 },
  allow_isi: false,
  payload_window_length: 128,
};

const DEFAULT_DERIVED: DerivedParameters = {
  num_preamble_symbols: 1,
  samples_per_symbol: 80,
  preamble_samples_with_cp: 80,
  payload_samples_with_cp: 160,
  total_frame_samples: 240,
  payload_window_length: 128,
  max_channel_delay_samples: 7,
  cp_margin_samples: 9,
  isi_free: true,
  expected_tap_power_uniform: 0.125,
  reference_tx_power: 1.0,
  bits_per_frame_by_modulation: { QPSK: 256, '16QAM': 512, '64QAM': 768 },
  label_mapping: { QPSK: 0, '16QAM': 1, '64QAM': 2 },
};

export const App: React.FC = () => {
  const [activeNav, setActiveNav] = useState<string>('overview');
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [activeConfig, setActiveConfig] = useState<OFDMConfigData>(DEFAULT_CONFIG);
  const [activeDerived, setActiveDerived] = useState<DerivedParameters>(DEFAULT_DERIVED);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const datasetRequest = useRef(0);

  // Latest runs per category for immediate inspection
  const [latestSingleFrameRun, setLatestSingleFrameRun] = useState<RunRecord | null>(null);
  const [latestSnrSweepRun, setLatestSnrSweepRun] = useState<RunRecord | null>(null);
  const [latestTestRun, setLatestTestRun] = useState<RunRecord | null>(null);
  const [historyRefreshCount, setHistoryRefreshCount] = useState<number>(0);

  // Quick action state & Glossary drawer
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [glossaryOpen, setGlossaryOpen] = useState<boolean>(false);
  const [glossaryActiveId, setGlossaryActiveId] = useState<string | null>(null);

  const refreshDatasets = useCallback(async () => {
    const request = ++datasetRequest.current;
    const items = await apiClient.listDatasets();
    if (request === datasetRequest.current) setDatasets(items);
  }, []);

  const refreshCapabilitiesAndDatasets = useCallback(async () => {
    try {
      const [cap] = await Promise.all([
        apiClient.getCapabilities(),
        refreshDatasets(),
      ]);
      setCapabilities(cap);
      return cap;
    } catch (err: any) {
      setBannerError(
        `Không thể kết nối tới dịch vụ máy chủ: ${err.message}`
      );
      return null;
    }
  }, [refreshDatasets]);

  useEffect(() => {
    if (activeNav !== 'dataset' && activeNav !== 'cnn') return;
    const refresh = () => {
      void refreshDatasets().catch((error: Error) => setBannerError(error.message));
    };
    refresh();
    window.addEventListener('focus', refresh);
    return () => window.removeEventListener('focus', refresh);
  }, [activeNav, refreshDatasets]);

  useEffect(() => {
    let cancelled = false;

    (async () => {
      const cap = await refreshCapabilitiesAndDatasets();
      if (!cap || cancelled) return;

      setActiveConfig(cap.baseline_config);
      setActiveDerived(cap.baseline_derived);

      // recent_runs is newest first. Select each category before fetching so
      // asynchronous state updates cannot select older runs or add requests.
      const recentRuns = cap.recent_runs || [];
      const selections = [
        {
          run: recentRuns.find((run) => run.run_type === 'single_frame' && run.status === 'succeeded'),
          update: setLatestSingleFrameRun,
        },
        {
          run: recentRuns.find((run) => run.run_type === 'snr_sweep' && run.status === 'succeeded'),
          update: setLatestSnrSweepRun,
        },
        {
          // Failed or running test suites remain available for inspection.
          run: recentRuns.find((run) => run.run_type === 'test_suite'),
          update: setLatestTestRun,
        },
      ];

      await Promise.all(selections.map(async ({ run, update }) => {
        if (!run) return;
        try {
          const fullRun = await apiClient.getRun(run.run_id);
          if (!cancelled) {
            // A newly completed run takes precedence over startup restoration.
            update((current) => current ?? fullRun);
          }
        } catch (err: any) {
          if (!cancelled) {
            setBannerError(`Không thể tải kết quả gần nhất: ${err.message}`);
          }
        }
      }));
    })();

    return () => {
      cancelled = true;
    };
  }, [refreshCapabilitiesAndDatasets]);

  const handleRunCompleted = async (run: RunRecord) => {
    const fullRun = await apiClient.getRun(run.run_id);
    if (fullRun.run_type === 'single_frame') {
      setLatestSingleFrameRun(fullRun);
    } else if (fullRun.run_type === 'snr_sweep') {
      setLatestSnrSweepRun(fullRun);
    } else if (fullRun.run_type === 'test_suite') {
      setLatestTestRun(fullRun);
    }
    setHistoryRefreshCount((c) => c + 1);
    await refreshCapabilitiesAndDatasets();
  };

  const handleQuickAction = async (
    action: 'single_frame' | 'test_suite' | 'dataset_demo'
  ) => {
    setBusyAction(action);
    setBannerError(null);
    try {
      if (action === 'single_frame') {
        const { run } = await apiClient.createJob(
          'single_frame',
          {
            config: activeConfig,
            mod_type: '16QAM',
            channel_type: 'rayleigh',
            snr_db: 15,
            frame_id: 0,
          },
          true
        );
        await handleRunCompleted(run);
        setActiveNav('ofdm_lab');
      } else if (action === 'test_suite') {
        const { run } = await apiClient.createJob(
          'test_suite',
          { group_id: 'all' },
          true
        );
        await handleRunCompleted(run);
        setActiveNav('test_suite');
      } else if (action === 'dataset_demo') {
        const { run } = await apiClient.createJob(
          'dataset_generate',
          {
            config: activeConfig,
            dataset_name: 'ofdm_demo_dataset',
            num_frames_per_condition: 10,
            snr_mode: 'demo',
            channel_types: ['awgn', 'rayleigh'],
          },
          true
        );
        await handleRunCompleted(run);
        setActiveNav('dataset');
      }
    } catch (err: any) {
      setBannerError(err.message || 'Lỗi khi thực hiện thao tác nhanh.');
    } finally {
      setBusyAction(null);
    }
  };

  const openGlossary = (id?: string) => {
    setGlossaryActiveId(id || null);
    setGlossaryOpen(true);
  };

  const navItems = [
    { id: 'overview', label: 'Tổng quan' },
    { id: 'test_suite', label: 'Kiểm chứng thuật toán' },
    { id: 'ofdm_lab', label: 'Mô phỏng phát – thu' },
    { id: 'dataset', label: 'Sinh dữ liệu Test' },
    { id: 'cnn', label: 'Nhận dạng CNN' },
    { id: 'history', label: 'Lịch sử & Đối chiếu' },
  ];
  const navIcons: Record<string, string> = {
    overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
    test_suite: 'M9 4H5v17h14V4h-4 M9 3h6v4H9z M8 13l3 3 5-6',
    ofdm_lab: 'M2 12h3l3-8 5 16 3-8h6',
    dataset: 'M4 6c0-4 16-4 16 0s-16 4-16 0v12c0 4 16 4 16 0V6 M4 12c0 4 16 4 16 0',
    cnn: 'M7 7h10v10H7z M9 2v5 M15 2v5 M9 17v5 M15 17v5 M2 9h5 M2 15h5 M17 9h5 M17 15h5',
    history: 'M3 11a9 9 0 1 1 2 7 M3 4v7h7 M12 7v5l3 2',
  };

  return (
    <div className="app-shell">
      <a className="skip-link" href="#workspace">Đến nội dung chính</a>
      {/* Top Navigation Bar */}
      <header className="top-header">
        <div className="top-header-inner">
          <div className="brand-block">
            <span className="brand-badge">OFDM & CNN</span>
            <div>
              <h1 className="brand-title">Hệ thống Mô phỏng OFDM & Nhận dạng Điều chế</h1>

            </div>
          </div>

          <nav className="nav-tabs" aria-label="Điều hướng chính">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-tab-btn ${activeNav === item.id ? 'active' : ''}`}
                aria-current={activeNav === item.id ? 'page' : undefined}
                onClick={() => setActiveNav(item.id)}
              >
                <svg className="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={navIcons[item.id]} /></svg>
                {item.label}
              </button>
            ))}
          </nav>

          <div className="header-actions">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => openGlossary()}
            >
              Từ điển khái niệm
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="main-container" id="workspace" tabIndex={-1}>
        <div className="workspace-heading"><h2>{navItems.find(item=>item.id===activeNav)?.label}</h2><span>OFDM & CNN Lab</span></div>
        {bannerError && (
          <div className="banner banner-error">
            <span>{bannerError}</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setBannerError(null)}
            >
              Đóng
            </button>
          </div>
        )}

        {activeNav === 'overview' && (
          <ErrorBoundary fallbackTitle="Lỗi hiển thị Tổng quan">
            <OverviewPage
              capabilities={capabilities}
              activeConfig={activeConfig}
              activeDerived={activeDerived}
              onNavigate={setActiveNav}
              onQuickAction={handleQuickAction}
              onOpenGlossary={openGlossary}
              busyAction={busyAction}
            />
          </ErrorBoundary>
        )}

        <Suspense fallback={
          <div className="card" role="status" aria-live="polite">
            Đang tải trang...
          </div>
        }>
        {activeNav === 'ofdm_lab' && (
          <ErrorBoundary fallbackTitle="Lỗi hiển thị Mô phỏng OFDM">
            <OfdmLabPage
              activeConfig={activeConfig}
              activeDerived={activeDerived}
              onConfigValidated={(cfg, derived) => {
                setActiveConfig(cfg);
                setActiveDerived(derived);
              }}
              latestSingleFrameRun={latestSingleFrameRun}
              latestSnrSweepRun={latestSnrSweepRun}
              onRunCompleted={handleRunCompleted}
              onOpenGlossary={openGlossary}
            />
          </ErrorBoundary>
        )}

        {activeNav === 'test_suite' && (
          <ErrorBoundary fallbackTitle="Lỗi hiển thị Bộ kiểm thử">
            <TestSuitePage
              testGroups={capabilities?.test_groups || []}
              latestTestRun={latestTestRun}
              onRunCompleted={handleRunCompleted}
            />
          </ErrorBoundary>
        )}

        {activeNav === 'dataset' && (
          <ErrorBoundary fallbackTitle="Lỗi hiển thị Dữ liệu">
            <DatasetPage
              activeConfig={activeConfig}
              datasets={datasets}
              onDatasetsChanged={async () => {
                await refreshCapabilitiesAndDatasets();
              }}
              onRunCompleted={handleRunCompleted}
            />
          </ErrorBoundary>
        )}

        {activeNav === 'cnn' && (
          <ErrorBoundary fallbackTitle="Lỗi hiển thị CNN">
            <CnnPage
              onOpenTestData={()=>setActiveNav('dataset')}
              datasets={datasets}
              initialReadiness={capabilities?.cnn_readiness || null}
              activeConfig={activeConfig}
              onDatasetsChanged={async () => { await refreshCapabilitiesAndDatasets(); }}
              onRunCompleted={handleRunCompleted}
            />
          </ErrorBoundary>
        )}

        {activeNav === 'history' && (
          <ErrorBoundary fallbackTitle="Lỗi hiển thị Lịch sử & so sánh">
            <HistoryComparePage refreshTrigger={historyRefreshCount} />
          </ErrorBoundary>
        )}
        </Suspense>
      </main>

      {/* Contextual Vietnamese Glossary Drawer */}
      <GlossaryDrawer
        open={glossaryOpen}
        activeId={glossaryActiveId}
        onClose={() => setGlossaryOpen(false)}
      />
    </div>
  );
};
