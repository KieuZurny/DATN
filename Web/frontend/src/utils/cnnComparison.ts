import type { CNNScenarioResult } from '../types/api';

export const snrRegions = {
  all: 'Tất cả SNR', low: 'Thấp: SNR < 0 dB', medium: 'Trung bình: 0 ≤ SNR < 10 dB', high: 'Cao: SNR ≥ 10 dB',
};
export type SNRRegion = keyof typeof snrRegions;

export function inRegion(snr: number, region: SNRRegion): boolean {
  return region === 'all' || (region === 'low' ? snr < 0 : region === 'medium' ? snr >= 0 && snr < 10 : snr >= 10);
}

export function confusionFor(row: CNNScenarioResult | undefined, channel: string, region: SNRRegion = 'all') {
  if (region === 'all') return channel ? row?.confusion_matrices_by_channel?.[channel] : row?.confusion_matrix;
  if (!row?.confusion_matrices_by_snr) return undefined;
  const matrices = Object.entries(row.confusion_matrices_by_snr).filter(([snr]) => inRegion(Number(snr), region))
    .map(([, group]) => channel ? group.by_channel[channel] : group.raw).filter((m): m is number[][] => !!m);
  if (!matrices.length) return undefined;
  return matrices.reduce((sum, matrix) => sum.map((line, i) => line.map((value, j) => value + matrix[i][j])),
    row.class_names.map(() => row.class_names.map(() => 0)));
}

export function matrixMetrics(matrix: number[][] | undefined) {
  if (!matrix) return null;
  const count = matrix.flat().reduce((sum, value) => sum + value, 0);
  if (!count) return null;
  const support = matrix.map((row) => row.reduce((sum, value) => sum + value, 0));
  const predicted = matrix.map((_, column) => matrix.reduce((sum, row) => sum + row[column], 0));
  const precision = matrix.map((row, i) => predicted[i] ? row[i] / predicted[i] : 0);
  const recall = matrix.map((row, i) => support[i] ? row[i] / support[i] : 0);
  const f1 = matrix.map((row, i) => support[i] + predicted[i] ? 2 * row[i] / (support[i] + predicted[i]) : 0);
  return { count, support, precision, recall, f1, predicted: predicted.map((v) => 100 * v / count),
    normalized: matrix.map((row, i) => row.map((v) => support[i] ? 100 * v / support[i] : null)),
    accuracy: matrix.reduce((sum, row, i) => sum + row[i], 0) / count,
    macro_f1: f1.reduce((sum, value) => sum + value, 0) / f1.length };
}

export function bestRateCurve(traces: Array<{ name: string; x: number[]; y: Array<number | null> }>) {
  const xs = [...new Set(traces.flatMap((trace) => trace.x))].sort((a, b) => a - b);
  const points = xs.map((x) => {
    const values = traces.map((trace) => ({ name: trace.name, value: trace.y[trace.x.indexOf(x)] }))
      .filter((p): p is { name: string; value: number } => typeof p.value === 'number' && Number.isFinite(p.value));
    if (!values.length) return { value: null, names: '' };
    const value = Math.max(...values.map((p) => p.value));
    return { value, names: values.filter((p) => p.value === value).map((p) => p.name).join(', ') };
  });
  return { type: 'scatter', mode: 'lines+markers', name: 'Cao nhất tại mỗi SNR', x: xs,
    y: points.map((p) => p.value), text: points.map((p) => p.names), connectgaps: false,
    line: { color: '#111827', width: 2.5, dash: 'dash' }, marker: { size: 5, symbol: 'diamond' },
    hovertemplate: 'SNR %{x} dB<br>Cao nhất: %{y:.2f}%<br>%{text}<extra></extra>' };
}

export function downloadReportCsv(filename: string, rows: Array<Array<string | number>>) {
  const csv = rows.map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8;' }));
  const link = document.createElement('a'); link.href = url; link.download = filename; link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
