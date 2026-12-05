import type { CNNBestRun, CNNRunSummary } from '../types/api';

export function compareValidation(a: CNNBestRun, b: CNNBestRun): number {
  return b.worst_macro_f1 - a.worst_macro_f1 || b.mean_macro_f1 - a.mean_macro_f1;
}

export function bestRunRecord(run: CNNRunSummary | undefined, branch: string): CNNBestRun | undefined {
  return run?.validation_records?.filter((record) => record.branch === branch).sort(compareValidation)[0];
}

export function bestSoFarTrace(history: Array<{ epoch: number; val_macro_f1_worst?: number }>) {
  let best: number | null = null;
  return {
    type: 'scatter', mode: 'lines', name: 'Tốt nhất đến hiện tại',
    x: history.map((h) => h.epoch),
    y: history.map((h) => {
      const value = h.val_macro_f1_worst;
      if (typeof value === 'number' && Number.isFinite(value)) best = Math.max(best ?? value, value);
      return best === null ? null : best * 100;
    }),
    line: { color: '#7c3aed', width: 2.5, shape: 'hv' },
    hovertemplate: 'Epoch %{x}<br>F1 tốt nhất đến hiện tại: %{y:.2f}%<extra></extra>',
  };
}
