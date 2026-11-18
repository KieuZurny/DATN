/** Short, contextual explanations for the OFDM controls. */
import React, { useEffect, useState } from 'react';

export interface GlossaryEntry {
  id: string;
  term: string;
  shortSummary: string;
  example?: string;
  formula?: string;
}

export const GLOSSARY_ENTRIES: GlossaryEntry[] = [
  {
    id: 'fft_ifft_axis',
    term: 'FFT / IFFT',
    shortSummary:
      'IFFT đổi tín hiệu từ miền tần số sang thời gian ở máy phát; FFT đổi ngược ở máy thu.',
    example: 'Mặc định: biến đổi 64 điểm, riêng cho từng ký hiệu OFDM.',
    formula: '∑ |x[n]|² = ∑ |X[k]|² với chuẩn trực chuẩn (norm="ortho").',
  },
  {
    id: 'cyclic_prefix',
    term: 'Tiền tố vòng (CP)',
    shortSummary:
      'CP sao chép các mẫu cuối lên đầu ký hiệu để chống nhiễu liên ký hiệu khi đủ dài.',
    example: 'Mặc định: 64 mẫu hữu ích + 16 mẫu CP = 80 mẫu/ký hiệu.',
    formula: 'N_CP ≥ num_taps − 1. Kênh 8 tap cần CP ít nhất 7 mẫu.',
  },
  {
    id: 'symbol_vs_sample',
    term: 'Khung OFDM và mẫu tín hiệu',
    shortSummary:
      'Mỗi khung gồm ký hiệu dẫn đường để ước lượng kênh và các ký hiệu mang dữ liệu.',
    example: 'Mặc định: (1 dẫn đường + 2 dữ liệu) × 80 = 240 mẫu.',
  },
  {
    id: 'rms_normalization',
    term: 'I/Q và chuẩn hóa RMS',
    shortSummary:
      'I/Q là phần thực/ảo của tín hiệu. Chuẩn hóa chung hai thành phần giúp công suất cửa sổ xấp xỉ 1, giữ quan hệ biên độ và pha.',
    example: 'Đầu vào CNN mặc định: (2, 128). Dữ liệu NPZ đã chuẩn hóa, không chuẩn hóa lại.',
    formula: 'z_norm = z / √(mean(|z|²) + ε_norm).',
  },
  {
    id: 'branches_abc',
    term: 'Ba nhánh A / B / C',
    shortSummary:
      'A: sau bỏ CP, trước FFT. B: sau FFT, trước cân bằng. C: sau cân bằng kênh.',
    example: 'Ba biểu diễn của cùng một khung thu; A ở miền thời gian, B/C ở miền tần số.',
  },
  {
    id: 'bpsk_preamble',
    term: 'Dẫn đường và ước lượng kênh LS',
    shortSummary:
      'Máy thu dùng chuỗi BPSK đã biết trong ký hiệu dẫn đường để ước lượng kênh, phục vụ cân bằng dữ liệu.',
    formula: 'Ĥ[k] = Y_preamble[k] / X_preamble[k].',
  },
  {
    id: 'zf_vs_norm_epsilon',
    term: 'Hệ số ổn định epsilon (ε)',
    shortSummary:
      'Số dương nhỏ giúp ổn định phép chia khi cân bằng kênh hoặc chuẩn hóa tín hiệu.',
    example: 'Mặc định: zf_epsilon = 10⁻⁶; norm_epsilon = 10⁻¹².',
    formula: 'ZF có điều hòa: X̂ = Y · conj(Ĥ) / (|Ĥ|² + ε_ZF).',
  },
  {
    id: 'seed_reproducibility',
    term: 'Seed và tái lập thí nghiệm',
    shortSummary:
      'Seed khởi tạo quá trình ngẫu nhiên để lặp lại thí nghiệm khi giữ nguyên cấu hình và môi trường.',
    example: 'Bit, kênh, nhiễu và chia tập dùng các bộ sinh ngẫu nhiên riêng.',
  },
];

interface GlossaryDrawerProps {
  open: boolean;
  activeId?: string | null;
  onClose: () => void;
}

export const GlossaryDrawer: React.FC<GlossaryDrawerProps> = ({
  open,
  activeId,
  onClose,
}) => {
  const [showAll, setShowAll] = useState<boolean>(!activeId);

  useEffect(() => {
    setShowAll(!activeId);
  }, [activeId, open]);

  if (!open) return null;

  const focusedEntry = GLOSSARY_ENTRIES.find((entry) => entry.id === activeId);
  const visibleEntries =
    !showAll && focusedEntry ? [focusedEntry] : GLOSSARY_ENTRIES;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(event) => event.stopPropagation()}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 16 }}>
          <div>
            <h3 style={{ margin: 0, fontSize: 16 }}>Từ điển khái niệm</h3>
            <div style={{ fontSize: 12, color: '#64748b', marginTop: 4 }}>
              Ý chính để tra cứu nhanh. Số liệu minh họa theo cấu hình mặc định.
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            Đóng
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {visibleEntries.map((item) => (
            <article
              key={item.id}
              style={{
                border: activeId === item.id ? '2px solid #1e40af' : '1px solid #e2e8f0',
                borderRadius: 8,
                padding: 12,
                background: activeId === item.id ? '#f8fafc' : '#ffffff',
              }}
            >
              <h4 style={{ margin: '0 0 6px', fontSize: 14, color: '#0f172a' }}>{item.term}</h4>
              <p style={{ margin: 0, fontSize: 13.5, color: '#1e293b', lineHeight: 1.5 }}>
                {item.shortSummary}
              </p>
              {item.example && (
                <p style={{ margin: '6px 0 0', fontSize: 12.5, color: '#475569', lineHeight: 1.5 }}>
                  {item.example}
                </p>
              )}
              {item.formula && (
                <details style={{ marginTop: 8, fontSize: 12.5 }}>
                  <summary style={{ cursor: 'pointer', color: '#1e40af' }}>Công thức</summary>
                  <div className="mono" style={{ marginTop: 6, padding: 8, borderRadius: 6, background: '#eff6ff', color: '#1e3a8a', overflowX: 'auto', lineHeight: 1.5 }}>
                    {item.formula}
                  </div>
                </details>
              )}
            </article>
          ))}
        </div>

        {focusedEntry && (
          <div style={{ marginTop: 14, textAlign: 'center' }}>
            <button type="button" className="btn btn-sm" onClick={() => setShowAll((value) => !value)}>
              {showAll ? 'Chỉ xem mục đang chọn' : 'Xem tất cả khái niệm'}
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
