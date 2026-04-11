interface TopbarProps {
  title?: string;
  breadcrumb?: string[];
  meta?: string;
}

export default function Topbar({
  title = 'Dashboard',
  breadcrumb = ['Universal Visual Representations', 'Dashboard'],
  meta,
}: TopbarProps) {
  return (
    <header
      style={{
        height: 'var(--topbar-height)',
        background: '#ffffff',
        borderBottom: '1px solid #e4e4e7',
        boxShadow: 'var(--shadow-sm)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0 32px',
        flexShrink: 0,
        position: 'sticky',
        top: 0,
        zIndex: 10,
      }}
    >
      {/* Breadcrumb */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        {breadcrumb.map((crumb, i) => (
          <span key={crumb} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {i > 0 && (
              <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden>
                <path
                  d="M5.5 2.5L9 7L5.5 11.5"
                  stroke="#d4d4d8"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
            <span
              style={{
                fontSize: i === 0 ? '0.875rem' : '0.8125rem',
                color: i === breadcrumb.length - 1 ? '#09090b' : '#71717a',
                fontWeight: i === breadcrumb.length - 1 ? 600 : 400,
                letterSpacing: i === breadcrumb.length - 1 ? '-0.01em' : '0',
              }}
            >
              {crumb}
            </span>
          </span>
        ))}
      </div>

      {/* Right side: meta info + status */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
        {meta && (
          <span
            style={{
              fontSize: '0.75rem',
              color: '#71717a',
              fontVariantNumeric: 'tabular-nums',
              letterSpacing: '0.02em',
            }}
          >
            {meta}
          </span>
        )}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            padding: '6px 12px',
            background: '#f0fdf4',
            border: '1px solid #dcfce7',
            borderRadius: 'var(--radius-button)',
            fontSize: '0.75rem',
            color: '#166534',
            fontWeight: 500,
            letterSpacing: '0.01em',
          }}
        >
          <span
            style={{
              width: 6,
              height: 6,
              borderRadius: '50%',
              background: '#16a34a',
              display: 'inline-block',
              boxShadow: '0 0 0 2px #f0fdf4',
            }}
          />
          Live
        </div>
      </div>
    </header>
  );
}
