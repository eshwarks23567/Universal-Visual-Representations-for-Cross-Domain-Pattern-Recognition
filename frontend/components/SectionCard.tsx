import React from 'react';

interface SectionCardProps {
  id?: string;
  title: string;
  description?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
  noPadding?: boolean;
}

export default function SectionCard({
  id,
  title,
  description,
  actions,
  children,
  noPadding,
}: SectionCardProps) {
  return (
    <section id={id} className="card transition-base">
      <div className="card-header">
        <div style={{ flex: 1 }}>
          <h2 className="text-h1" style={{ marginBottom: description ? '4px' : 0, letterSpacing: '-0.01em' }}>
            {title}
          </h2>
          {description && (
            <p className="text-small" style={{ marginTop: '4px', color: '#71717a' }}>
              {description}
            </p>
          )}
        </div>
        {actions && <div style={{ marginLeft: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>{actions}</div>}
      </div>
      <div style={noPadding ? undefined : { padding: '24px' }}>
        {children}
      </div>
    </section>
  );
}
