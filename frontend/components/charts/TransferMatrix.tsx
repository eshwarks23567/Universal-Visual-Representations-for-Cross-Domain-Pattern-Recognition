import type { TransferMatrix } from '@/lib/data';

// ─── Domain config ─────────────────────────────────────────────────────────

const DOMAIN_META: Record<string, { short: string; label: string; color: string }> = {
  stl10:          { short: 'STL-10',  label: 'Natural Images',    color: '#440154' },
  eurosat:        { short: 'EuroSAT', label: 'Satellite',         color: '#31688e' },
  nih_chest_xray: { short: 'NIH',     label: 'Medical X-ray',     color: '#35b779' },
  mvtec_ad:       { short: 'MVTec',   label: 'Industrial',        color: '#fde725' },
};

const DEFAULT_DOMAINS = ['stl10', 'eurosat', 'nih_chest_xray', 'mvtec_ad'];

// ─── Color interpolation ───────────────────────────────────────────────────

function getCellStyle(value: number, isDiagonal: boolean): React.CSSProperties {
  if (isDiagonal) {
    return {
      background: `rgba(37, 99, 235, ${0.12 + value * 0.8})`,
      border: '2px solid rgba(37, 99, 235, 0.4)',
      color: value > 0.4 ? '#ffffff' : '#1e3a8a',
    };
  }
  const alpha = 0.04 + value * 0.76;
  return {
    background: `rgba(37, 99, 235, ${alpha.toFixed(3)})`,
    color: value > 0.5 ? '#ffffff' : '#1e40af',
  };
}

// ─── Empty state ───────────────────────────────────────────────────────────

function EmptyState() {
  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '48px 24px',
        gap: '12px',
        border: '1px dashed #e4e4e7',
        borderRadius: '8px',
      }}
    >
      <svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden>
        <rect x="2" y="2" width="12" height="12" rx="2" fill="#e4e4e7" />
        <rect x="18" y="2" width="12" height="12" rx="2" fill="#e4e4e7" />
        <rect x="2" y="18" width="12" height="12" rx="2" fill="#e4e4e7" />
        <rect x="18" y="18" width="12" height="12" rx="2" fill="#e4e4e7" />
      </svg>
      <p style={{ fontSize: '0.875rem', color: '#71717a', textAlign: 'center', margin: 0 }}>
        No transfer data yet
      </p>
      <code
        style={{
          fontSize: '0.6875rem',
          color: '#a1a1aa',
          background: '#f4f4f5',
          padding: '4px 10px',
          borderRadius: '4px',
          fontFamily: 'ui-monospace, monospace',
        }}
      >
        python scripts/week4_cross_domain_transfer.py
      </code>
    </div>
  );
}

// ─── Main chart ────────────────────────────────────────────────────────────

interface TransferMatrixProps {
  data: TransferMatrix | null;
}

function toMatrixObject(data: TransferMatrix | null): Record<string, Record<string, number>> | null {
  if (!data) return null;

  if (data.matrix) return data.matrix;

  const domains = data.domains ?? DEFAULT_DOMAINS;
  const tm = data.transfer_matrix;
  if (!Array.isArray(tm) || domains.length === 0) return null;

  const mapped: Record<string, Record<string, number>> = {};
  domains.forEach((src, i) => {
    mapped[src] = {};
    domains.forEach((tgt, j) => {
      const v = tm?.[i]?.[j];
      mapped[src][tgt] = typeof v === 'number' ? v : 0;
    });
  });

  return mapped;
}

export default function TransferMatrix({ data }: TransferMatrixProps) {
  const domains = data?.domains ?? DEFAULT_DOMAINS;
  const matrix = toMatrixObject(data);

  if (!matrix) return <EmptyState />;

  // Compute global min/max for legend
  const allValues = domains.flatMap((src) =>
    domains.map((tgt) => matrix[src]?.[tgt] ?? 0)
  );
  const minVal = Math.min(...allValues);
  const maxVal = Math.max(...allValues);

  // Mean off-diagonal transfer
  const offDiag = domains.flatMap((src, i) =>
    domains
      .filter((_, j) => i !== j)
      .map((tgt) => matrix[src]?.[tgt] ?? 0)
  );
  const meanTransfer = offDiag.length
    ? offDiag.reduce((a, b) => a + b, 0) / offDiag.length
    : null;

  const CELL_SIZE = 72;
  const LABEL_W = 80;

  return (
    <div>
      {/* Summary stats */}
      {meanTransfer !== null && (
        <div
          style={{
            display: 'flex',
            gap: '24px',
            marginBottom: '20px',
            padding: '12px 16px',
            background: '#f9f9fb',
            borderRadius: '8px',
            border: '1px solid #f0f0f2',
          }}
        >
          <div>
            <p className="text-h2" style={{ marginBottom: 4 }}>Mean Transfer Score</p>
            <p
              style={{
                fontSize: '1.25rem',
                fontWeight: 700,
                color: 'var(--color-accent)',
                letterSpacing: '-0.03em',
              }}
            >
              {(meanTransfer * 100).toFixed(1)}%
            </p>
          </div>
          <div
            style={{ width: 1, background: '#e4e4e7', flexShrink: 0 }}
          />
          <div>
            <p className="text-h2" style={{ marginBottom: 4 }}>Range</p>
            <p
              style={{
                fontSize: '1.25rem',
                fontWeight: 700,
                color: '#09090b',
                letterSpacing: '-0.03em',
              }}
            >
              {(minVal * 100).toFixed(0)}–{(maxVal * 100).toFixed(0)}%
            </p>
          </div>
          <div
            style={{ width: 1, background: '#e4e4e7', flexShrink: 0 }}
          />
          <div>
            <p className="text-h2" style={{ marginBottom: 4 }}>Domain Pairs</p>
            <p
              style={{
                fontSize: '1.25rem',
                fontWeight: 700,
                color: '#09090b',
                letterSpacing: '-0.03em',
              }}
            >
              {domains.length}&nbsp;×&nbsp;{domains.length}
            </p>
          </div>
        </div>
      )}

      {/* Matrix grid */}
      <div style={{ overflowX: 'auto' }}>
        <div
          style={{
            display: 'inline-block',
            minWidth: 'max-content',
          }}
        >
          {/* Column headers */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: `${LABEL_W}px repeat(${domains.length}, ${CELL_SIZE}px)`,
              marginBottom: '6px',
            }}
          >
            {/* corner spacer */}
            <div />
            {domains.map((d) => {
              const meta = DOMAIN_META[d];
              return (
                <div
                  key={d}
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    gap: '4px',
                    padding: '0 4px 8px',
                    borderBottom: `2px solid ${meta?.color ?? '#e4e4e7'}`,
                  }}
                >
                  <span
                    style={{
                      fontSize: '0.75rem',
                      fontWeight: 600,
                      color: '#09090b',
                    }}
                  >
                    {meta?.short ?? d}
                  </span>
                  <span style={{ fontSize: '0.625rem', color: '#a1a1aa' }}>
                    {meta?.label ?? d}
                  </span>
                </div>
              );
            })}
          </div>

          {/* Rows */}
          <div
            style={{
              display: 'grid',
              gridTemplateRows: `repeat(${domains.length}, ${CELL_SIZE}px)`,
              gap: '3px',
            }}
          >
            {domains.map((src, rowIdx) => {
              const meta = DOMAIN_META[src];
              return (
                <div
                  key={src}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: `${LABEL_W}px repeat(${domains.length}, ${CELL_SIZE}px)`,
                    gap: '3px',
                  }}
                >
                  {/* Row label */}
                  <div
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'center',
                      paddingRight: '12px',
                    }}
                  >
                    <span
                      style={{
                        fontSize: '0.75rem',
                        fontWeight: 600,
                        color: '#09090b',
                      }}
                    >
                      {meta?.short ?? src}
                    </span>
                    <span style={{ fontSize: '0.625rem', color: '#a1a1aa' }}>
                      {meta?.label ?? src}
                    </span>
                  </div>

                  {/* Data cells */}
                  {domains.map((tgt, colIdx) => {
                    const value = matrix[src]?.[tgt] ?? 0;
                    const isDiag = rowIdx === colIdx;
                    const cellStyle = getCellStyle(value, isDiag);

                    return (
                      <div
                        key={tgt}
                        title={`${meta?.short ?? src} → ${DOMAIN_META[tgt]?.short ?? tgt}: ${(value * 100).toFixed(1)}%`}
                        style={{
                          borderRadius: '6px',
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          justifyContent: 'center',
                          gap: '2px',
                          cursor: 'default',
                          transition: 'opacity 150ms',
                          ...cellStyle,
                        }}
                      >
                        <span
                          style={{
                            fontSize: '1rem',
                            fontWeight: 700,
                            letterSpacing: '-0.02em',
                            lineHeight: 1,
                            fontVariantNumeric: 'tabular-nums',
                          }}
                        >
                          {(value * 100).toFixed(0)}
                          <span style={{ fontSize: '0.6875rem', fontWeight: 500, opacity: 0.8 }}>%</span>
                        </span>
                        {isDiag && (
                          <span
                            style={{
                              fontSize: '0.5625rem',
                              opacity: 0.7,
                              letterSpacing: '0.06em',
                              textTransform: 'uppercase',
                            }}
                          >
                            self
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>

          {/* Axis labels */}
          <div
            style={{
              display: 'flex',
              marginTop: '16px',
              gap: '32px',
            }}
          >
            <p className="text-caption" style={{ width: LABEL_W }}>Source domain</p>
            <p className="text-caption">Target domain (column) — higher is better cross-domain transfer</p>
          </div>
        </div>
      </div>

      {/* Color scale legend */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '10px',
          marginTop: '16px',
        }}
      >
        <span className="text-caption">0%</span>
        <div
          style={{
            height: '8px',
            flex: 1,
            maxWidth: '200px',
            borderRadius: '4px',
            background:
              'linear-gradient(to right, rgba(37,99,235,0.08), rgba(37,99,235,0.85))',
            border: '1px solid #e4e4e7',
          }}
        />
        <span className="text-caption">100%</span>
        <span
          className="text-caption"
          style={{ marginLeft: '8px', color: '#a1a1aa' }}
        >
          Transfer accuracy
        </span>
      </div>
    </div>
  );
}
