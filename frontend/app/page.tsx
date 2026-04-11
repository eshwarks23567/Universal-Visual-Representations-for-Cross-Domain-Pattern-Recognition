import { getAllArtifactData } from '@/lib/data';
import type { AblationRun, EmbeddingGeometry, Week1DatasetSummary } from '@/lib/data';
import SectionCard from '@/components/SectionCard';
import MetricCard from '@/components/MetricCard';
import { AvailableBadge } from '@/components/StatusBadge';
import TransferMatrix from '@/components/charts/TransferMatrix';
import TransferPlayground from '@/components/TransferPlayground';

export const dynamic = 'force-dynamic';

// ─── Small helpers (server-only) ────────────────────────────────────────────

function EmptyState({ command }: { command?: string }) {
  return (
    <div
      style={{
        padding: '32px 24px',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: '10px',
        border: '1px dashed #e4e4e7',
        borderRadius: '8px',
        textAlign: 'center',
      }}
    >
      <p style={{ fontSize: '0.875rem', color: '#71717a', margin: 0 }}>
        No data yet
      </p>
      {command && (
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
          {command}
        </code>
      )}
    </div>
  );
}

function ImagePanel({ src, alt, command }: { src: string | null; alt: string; command?: string }) {
  if (!src) return <EmptyState command={command} />;
  return (
    <div style={{ borderRadius: '8px', overflow: 'hidden', border: '1px solid #e4e4e7' }}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={alt} style={{ display: 'block', width: '100%', height: 'auto' }} />
    </div>
  );
}

function DatasetTable({ summary }: { summary: Week1DatasetSummary }) {
  const domains = Object.entries(summary);
  const total = domains.reduce((acc, [, v]) => {
    const count = typeof v === 'number' ? v : (v?.count ?? v?.total ?? 0);
    return acc + Number(count);
  }, 0);

  return (
    <div>
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr style={{ borderBottom: '1px solid #f0f0f2' }}>
            {['Domain', 'Images', 'Share'].map((h) => (
              <th
                key={h}
                style={{
                  textAlign: 'left',
                  padding: '6px 0',
                  fontSize: '0.6875rem',
                  fontWeight: 600,
                  letterSpacing: '0.06em',
                  textTransform: 'uppercase',
                  color: '#a1a1aa',
                }}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {domains.map(([domain, info]) => {
            const count =
              typeof info === 'number'
                ? info
                : Number(info?.count ?? info?.total ?? 0);
            const pct = total > 0 ? ((count / total) * 100).toFixed(1) : '0';
            const barPct = total > 0 ? (count / total) * 100 : 0;
            return (
              <tr key={domain} style={{ borderBottom: '1px solid #f9f9fb' }}>
                <td style={{ padding: '10px 0', fontSize: '0.8125rem', fontWeight: 500, color: '#09090b' }}>
                  {domain.replace(/_/g, ' ')}
                </td>
                <td
                  style={{
                    padding: '10px 0',
                    fontSize: '0.8125rem',
                    color: '#52525b',
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  {count.toLocaleString()}
                </td>
                <td style={{ padding: '10px 0', width: '40%' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <div
                      style={{
                        flex: 1,
                        height: 4,
                        background: '#f4f4f5',
                        borderRadius: 4,
                        overflow: 'hidden',
                      }}
                    >
                      <div
                        style={{
                          height: '100%',
                          width: `${barPct}%`,
                          background: 'var(--color-accent)',
                          borderRadius: 4,
                        }}
                      />
                    </div>
                    <span
                      style={{
                        fontSize: '0.75rem',
                        color: '#71717a',
                        width: '36px',
                        textAlign: 'right',
                        flexShrink: 0,
                        fontVariantNumeric: 'tabular-nums',
                      }}
                    >
                      {pct}%
                    </span>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr style={{ borderTop: '1px solid #e4e4e7' }}>
            <td
              colSpan={2}
              style={{
                paddingTop: '8px',
                fontSize: '0.75rem',
                fontWeight: 600,
                color: '#09090b',
              }}
            >
              Total
            </td>
            <td
              style={{
                paddingTop: '8px',
                fontSize: '0.75rem',
                fontWeight: 600,
                color: '#09090b',
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              {total.toLocaleString()}
            </td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

function GeometryMetrics({ geo }: { geo: EmbeddingGeometry }) {
  const metrics = [
    { label: 'Embedding Dim', value: geo.embedding_dim?.toLocaleString() ?? '—' },
    { label: 'Samples', value: geo.n_samples?.toLocaleString() ?? '—' },
    {
      label: 'Participation Ratio',
      value: geo.participation_ratio != null ? geo.participation_ratio.toFixed(1) : '—',
    },
    {
      label: 'Isotropy Ratio',
      value: geo.isotropy_ratio != null ? geo.isotropy_ratio.toFixed(4) : '—',
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
      {metrics.map(({ label, value }) => (
        <div
          key={label}
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            padding: '10px 0',
            borderBottom: '1px solid #f4f4f5',
          }}
        >
          <span style={{ fontSize: '0.8125rem', color: '#52525b' }}>{label}</span>
          <span
            style={{
              fontSize: '0.9375rem',
              fontWeight: 700,
              color: '#09090b',
              letterSpacing: '-0.02em',
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {value}
          </span>
        </div>
      ))}

      {geo.explained_variance_top10 && geo.explained_variance_top10.length > 0 && (
        <div style={{ marginTop: '4px' }}>
          <p className="text-h2" style={{ marginBottom: '10px' }}>
            Top-10 Explained Variance
          </p>
          <div style={{ display: 'flex', gap: '3px', alignItems: 'flex-end', height: '48px' }}>
            {geo.explained_variance_top10.map((v, i) => (
              <div
                key={i}
                title={`PC${i + 1}: ${(v * 100).toFixed(1)}%`}
                style={{
                  flex: 1,
                  background: 'var(--color-accent)',
                  opacity: 0.2 + 0.8 * (1 - i / 10),
                  borderRadius: '3px 3px 0 0',
                  height: `${Math.max(v * 300, 4)}%`,
                }}
              />
            ))}
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '4px' }}>
            <span className="text-caption">PC1</span>
            <span className="text-caption">PC10</span>
          </div>
        </div>
      )}
    </div>
  );
}

function AblationTable({ runs }: { runs: AblationRun[] }) {
  const STATUS_COLOR: Record<string, string> = {
    planned:   '#a1a1aa',
    running:   '#2563eb',
    completed: '#16a34a',
    done:      '#16a34a',
    failed:    '#dc2626',
  };

  return (
    <table style={{ width: '100%', borderCollapse: 'collapse' }}>
      <thead>
        <tr style={{ borderBottom: '1px solid #f0f0f2' }}>
          {['Run', 'Status', 'Notes'].map((h) => (
            <th
              key={h}
              style={{
                textAlign: 'left',
                padding: '6px 0',
                fontSize: '0.6875rem',
                fontWeight: 600,
                letterSpacing: '0.06em',
                textTransform: 'uppercase',
                color: '#a1a1aa',
              }}
            >
              {h}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {runs.map((run, i) => {
          const status = String(run.status ?? 'planned').toLowerCase();
          const color = STATUS_COLOR[status] ?? '#a1a1aa';
          return (
            <tr key={i} style={{ borderBottom: '1px solid #f9f9fb' }}>
              <td style={{ padding: '10px 0', fontSize: '0.8125rem', fontWeight: 500, color: '#09090b' }}>
                {run.name ?? `Run ${i + 1}`}
              </td>
              <td style={{ padding: '10px 0' }}>
                <span
                  style={{
                    fontSize: '0.6875rem',
                    fontWeight: 600,
                    color,
                    background: `${color}14`,
                    padding: '2px 7px',
                    borderRadius: '4px',
                    letterSpacing: '0.04em',
                    textTransform: 'uppercase',
                  }}
                >
                  {status}
                </span>
              </td>
              <td style={{ padding: '10px 0', fontSize: '0.75rem', color: '#71717a' }}>
                {String(run.notes ?? run.metrics ?? '—')}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

// ─── Page ────────────────────────────────────────────────────────────────────

export default function Dashboard() {
  const data = getAllArtifactData();

  // Compute total images
  const totalImages = data.week1DatasetSummary
    ? Object.values(data.week1DatasetSummary).reduce((acc, v) => {
        const n = typeof v === 'number' ? v : Number(v?.count ?? v?.total ?? 0);
        return acc + n;
      }, 0)
    : null;

  return (
    <div style={{ maxWidth: '1200px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '24px' }}>

      {/* Page title */}
      <div>
        <h1 className="text-display" style={{ marginBottom: '4px' }}>
          Universal Visual Representations
        </h1>
        <p className="text-body" style={{ color: '#71717a' }}>
          Cross-domain self-supervised learning across STL10, EuroSAT, NIH X-ray, and MVTec AD
        </p>
      </div>

      {/* ── Metric strip ─────────────────────────────────────────────────── */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '12px' }}>
        <MetricCard
          label="Domains"
          value="4"
          sub="STL10 · EuroSAT · NIH · MVTec"
        />
        <MetricCard
          label="Total Images"
          value={totalImages != null ? totalImages.toLocaleString() : '—'}
          sub={totalImages != null ? 'Across all domains' : 'Run Week 1 audit'}
        />
        <MetricCard
          label="SSL Methods"
          value="2"
          sub={`SimCLR${data.checkpoints.simclr ? ' ✓' : ''} · DINO${data.checkpoints.dino ? ' ✓' : ''}`}
        />
      </div>

      <SectionCard
        id="dataset"
        title="Dataset Audit"
        description="Image counts per domain"
        actions={<AvailableBadge available={!!data.week1DatasetSummary} />}
      >
        {data.week1DatasetSummary ? (
          <DatasetTable summary={data.week1DatasetSummary} />
        ) : (
          <EmptyState command="python scripts/week1_data_audit.py" />
        )}
      </SectionCard>

      {/* ── UMAP ─────────────────────────────────────────────────────────── */}
      <SectionCard
        id="embeddings"
        title="Embedding Projection"
        description="UMAP visualization of learned representations across domains"
        actions={<AvailableBadge available={!!data.images.umapDomain} />}
      >
        <ImagePanel
          src={data.images.umapDomain}
          alt="UMAP domain projection"
          command="python scripts/evaluate_embeddings.py"
        />
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', marginTop: '12px' }}>
          {[
            { key: 'stl10', label: 'STL10', color: '#440154' },
            { key: 'eurosat', label: 'EuroSAT', color: '#31688e' },
            { key: 'nih', label: 'NIH Chest X-ray', color: '#35b779' },
            { key: 'mvtec', label: 'MVTec AD', color: '#fde725', textColor: '#1f2937' },
          ].map((item) => (
            <div key={item.key} style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: '50%',
                  display: 'inline-block',
                  background: item.color,
                  border: '1px solid #d4d4d8',
                }}
              />
              <span style={{ fontSize: '0.75rem', color: item.textColor ?? '#52525b' }}>{item.label}</span>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* ── Transfer Matrix ──────────────────────────────────────────────── */}
      <SectionCard
        id="transfer"
        title="Cross-Domain Transfer Matrix"
        description="Linear probe accuracy when training on source domain and evaluating on target"
        actions={<AvailableBadge available={!!data.week4CrossDomainTransfer} />}
      >
        <TransferMatrix data={data.week4CrossDomainTransfer} />
      </SectionCard>

      {/* ── Transfer Learning Playground ────────────────────────────────── */}
      <SectionCard
        id="playground"
        title="Transfer Learning Playground"
        description="Upload images to get instant multi-domain scores"
      >
        <TransferPlayground />
      </SectionCard>

    </div>
  );
}
