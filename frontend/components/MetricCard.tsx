interface MetricCardProps {
  label: string;
  value: string | number;
  sub?: string;
  accent?: boolean;
}

export default function MetricCard({ label, value, sub, accent }: MetricCardProps) {
  return (
    <div className="metric-card">
      <p className="metric-card-label">{label}</p>
      <p
        className={accent ? 'metric-card-accent' : ''}
        style={{
          fontSize: '1.75rem',
          fontWeight: 700,
          letterSpacing: '-0.02em',
          lineHeight: 1.1,
          marginBottom: sub ? '8px' : 0,
        }}
      >
        {value}
      </p>
      {sub && (
        <p className="text-caption" style={{ marginTop: '6px', color: '#a1a1aa' }}>{sub}</p>
      )}
    </div>
  );
}
