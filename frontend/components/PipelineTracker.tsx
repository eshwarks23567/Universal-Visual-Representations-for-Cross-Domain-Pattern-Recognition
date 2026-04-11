import type { PipelineStep } from '@/lib/data';

interface PipelineTrackerProps {
  steps: readonly PipelineStep[];
}

const WEEK_COLORS: Record<number, string> = {
  1: '#8b5cf6',
  2: '#2563eb',
  3: '#0891b2',
  4: '#059669',
  5: '#d97706',
  6: '#db2777',
};

export default function PipelineTracker({ steps }: PipelineTrackerProps) {
  const completedCount = steps.filter((s) => s.done).length;

  return (
    <div>
      {/* Progress header */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: '16px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'baseline', gap: '6px' }}>
          <span
            style={{
              fontSize: '1.5rem',
              fontWeight: 700,
              letterSpacing: '-0.03em',
              color: '#09090b',
            }}
          >
            {completedCount}
          </span>
          <span style={{ fontSize: '0.875rem', color: '#71717a' }}>
            / {steps.length} steps complete
          </span>
        </div>
        <span
          style={{
            fontSize: '0.8125rem',
            fontWeight: 600,
            color: 'var(--color-accent)',
          }}
        >
          {Math.round((completedCount / steps.length) * 100)}%
        </span>
      </div>

      {/* Progress bar */}
      <div
        style={{
          height: 4,
          background: '#f4f4f5',
          borderRadius: 4,
          marginBottom: '24px',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            height: '100%',
            width: `${(completedCount / steps.length) * 100}%`,
            background: 'var(--color-accent)',
            borderRadius: 4,
            transition: 'width 600ms cubic-bezier(0.4, 0, 0.2, 1)',
          }}
        />
      </div>

      {/* Step list */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
        {steps.map((step, i) => {
          const isLast = i === steps.length - 1;
          const weekColor = WEEK_COLORS[step.week] ?? '#71717a';

          return (
            <div key={i} style={{ display: 'flex', gap: '12px' }}>
              {/* Timeline */}
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  flexShrink: 0,
                  width: 20,
                }}
              >
                {/* Dot */}
                <div
                  style={{
                    width: 20,
                    height: 20,
                    borderRadius: '50%',
                    border: `2px solid ${step.done ? weekColor : '#e4e4e7'}`,
                    background: step.done ? weekColor : '#ffffff',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    flexShrink: 0,
                    transition: 'all 200ms',
                  }}
                >
                  {step.done && (
                    <svg width="9" height="9" viewBox="0 0 9 9" fill="none" aria-hidden>
                      <path
                        d="M1.5 4.5L3.5 6.5L7.5 2.5"
                        stroke="white"
                        strokeWidth="1.5"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  )}
                </div>
                {/* Connector line */}
                {!isLast && (
                  <div
                    style={{
                      width: 1,
                      flex: 1,
                      minHeight: '28px',
                      background: step.done ? weekColor : '#e4e4e7',
                      opacity: step.done ? 0.4 : 1,
                      margin: '2px 0',
                    }}
                  />
                )}
              </div>

              {/* Content */}
              <div
                style={{
                  paddingBottom: isLast ? 0 : '20px',
                  paddingTop: '1px',
                  flex: 1,
                  minWidth: 0,
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '8px',
                    marginBottom: '2px',
                  }}
                >
                  <span
                    style={{
                      fontSize: '0.6875rem',
                      fontWeight: 600,
                      color: weekColor,
                      background: `${weekColor}14`,
                      padding: '1px 6px',
                      borderRadius: 4,
                      letterSpacing: '0.04em',
                      textTransform: 'uppercase',
                      flexShrink: 0,
                    }}
                  >
                    W{step.week}
                  </span>
                  <span
                    style={{
                      fontSize: '0.8125rem',
                      fontWeight: 500,
                      color: step.done ? '#09090b' : '#52525b',
                    }}
                  >
                    {step.label}
                  </span>
                </div>
                <p
                  style={{
                    fontSize: '0.75rem',
                    color: '#a1a1aa',
                    lineHeight: 1.4,
                    margin: 0,
                  }}
                >
                  {step.description}
                </p>
                {!step.done && (
                  <code
                    style={{
                      display: 'inline-block',
                      marginTop: '4px',
                      fontSize: '0.6875rem',
                      color: '#71717a',
                      background: '#f4f4f5',
                      padding: '2px 6px',
                      borderRadius: 4,
                      fontFamily: 'ui-monospace, monospace',
                    }}
                  >
                    {step.command}
                  </code>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
