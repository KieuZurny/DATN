import { lazy, Suspense } from 'react';
import type { PlotViewProps } from './PlotViewRenderer';

export type { PlotViewProps } from './PlotViewRenderer';

// Load Plotly only when a chart is actually rendered, not when opening a page.
const LazyPlotView = lazy(() =>
  import('./PlotViewRenderer').then((module) => ({ default: module.PlotView }))
);

export const PlotView = (props: PlotViewProps) => (
  <Suspense fallback={
    <div
      className="card"
      role="status"
      aria-live="polite"
      style={{ minHeight: props.height ?? 330, display: 'grid', placeItems: 'center' }}
    >
      Đang tải biểu đồ...
    </div>
  }>
    <LazyPlotView {...props} />
  </Suspense>
);
