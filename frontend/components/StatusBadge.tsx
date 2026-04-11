type Status = 'completed' | 'running' | 'pending' | 'failed';

const STYLES: Record<Status, React.CSSProperties> = {
  completed: {
    backgroundColor: '#dcfce7',
    color: '#166534',
    borderColor: '#bbf7d0',
  },
  running: {
    backgroundColor: '#e0e9ff',
    color: '#1e3a8a',
    borderColor: '#bfdbfe',
  },
  pending: {
    backgroundColor: '#f4f4f5',
    color: '#71717a',
    borderColor: '#e4e4e7',
  },
  failed: {
    backgroundColor: '#fee2e2',
    color: '#b91c1c',
    borderColor: '#fecaca',
  },
};

const LABELS: Record<Status, string> = {
  completed: 'Completed',
  running:   'Running',
  pending:   'Pending',
  failed:    'Failed',
};

const INDICATOR_COLOR: Record<Status, string> = {
  completed: '#16a34a',
  running:   '#2563eb',
  pending:   '#a1a1aa',
  failed:    '#dc2626',
};

interface StatusBadgeProps {
  status: Status;
  label?: string;
}

export default function StatusBadge({ status, label }: StatusBadgeProps) {
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '6px',
        paddingLeft: '8px',
        paddingRight: '10px',
        paddingTop: '4px',
        paddingBottom: '4px',
        fontSize: '0.75rem',
        fontWeight: 500,
        letterSpacing: '0.03em',
        border: '1px solid',
        borderRadius: 'var(--radius-badge)',
        ...STYLES[status],
      }}
    >
      <span
        style={{
          width: 6,
          height: 6,
          borderRadius: '50%',
          backgroundColor: INDICATOR_COLOR[status],
          flexShrink: 0,
          boxShadow: `0 0 0 2px ${STYLES[status].backgroundColor}`,
        }}
      />
      {label ?? LABELS[status]}
    </span>
  );
}

/** Convenience wrapper: boolean → completed | pending */
export function AvailableBadge({ available }: { available: boolean }) {
  return <StatusBadge status={available ? 'completed' : 'pending'} />;
}
