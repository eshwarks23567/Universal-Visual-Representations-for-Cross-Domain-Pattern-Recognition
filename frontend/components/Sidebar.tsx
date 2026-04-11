'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';

// ─── Navigation structure ──────────────────────────────────────────────────

const NAV = [
  {
    section: 'Overview',
    items: [
      { label: 'Dashboard', href: '/' },
    ],
  },
  {
    section: 'Pipeline',
    items: [
      { label: 'Data Audit',       href: '/#dataset' },
      { label: 'Embeddings',       href: '/#embeddings' },
    ],
  },
  {
    section: 'Analysis',
    items: [
      { label: 'Transfer Matrix',  href: '/#transfer' },
      { label: 'Invariance',       href: '/#analysis' },
      { label: 'Geometry',         href: '/#geometry' },
    ],
  },
];

// ─── Icon ──────────────────────────────────────────────────────────────────

function GridIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden>
      <rect x="1" y="1" width="5" height="5" rx="1" fill="currentColor" opacity=".6" />
      <rect x="8" y="1" width="5" height="5" rx="1" fill="currentColor" opacity=".6" />
      <rect x="1" y="8" width="5" height="5" rx="1" fill="currentColor" opacity=".6" />
      <rect x="8" y="8" width="5" height="5" rx="1" fill="currentColor" opacity=".6" />
    </svg>
  );
}

// ─── Component ────────────────────────────────────────────────────────────

export default function Sidebar() {
  const pathname = usePathname();
  const [activeHash, setActiveHash] = useState('');

  useEffect(() => {
    const updateHash = () => setActiveHash(window.location.hash || '');
    updateHash();
    window.addEventListener('hashchange', updateHash);
    return () => window.removeEventListener('hashchange', updateHash);
  }, []);

  return (
    <aside
      style={{
        width: 'var(--sidebar-width)',
        minWidth: 'var(--sidebar-width)',
        background: 'var(--color-sidebar-bg)',
        borderRight: '1px solid var(--color-sidebar-border)',
        display: 'flex',
        flexDirection: 'column',
        height: '100vh',
        position: 'sticky',
        top: 0,
        overflowY: 'auto',
      }}
    >
      {/* Logo / Project identity */}
      <div
        style={{
          height: 'var(--topbar-height)',
          display: 'flex',
          alignItems: 'center',
          padding: '0 16px',
          borderBottom: '1px solid var(--color-sidebar-border)',
          flexShrink: 0,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div
            style={{
              width: 28,
              height: 28,
              background: 'var(--color-accent)',
              borderRadius: 6,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            <GridIcon />
          </div>
          <div>
            <p
              style={{
                color: '#ffffff',
                fontWeight: 600,
                fontSize: '0.8125rem',
                lineHeight: 1.2,
                letterSpacing: '-0.01em',
              }}
            >
              UVR Dashboard
            </p>
            <p
              style={{
                color: 'var(--color-sidebar-text)',
                fontSize: '0.6875rem',
                lineHeight: 1,
                marginTop: 2,
              }}
            >
              Research
            </p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav style={{ flex: 1, padding: '16px 8px', overflowY: 'auto' }}>
        {NAV.map((group) => (
          <div key={group.section} style={{ marginBottom: '24px' }}>
            <p
              style={{
                fontSize: '0.625rem',
                fontWeight: 600,
                letterSpacing: '0.1em',
                textTransform: 'uppercase',
                color: '#3f3f46',
                padding: '0 8px',
                marginBottom: '4px',
              }}
            >
              {group.section}
            </p>
            {group.items.map((item) => {
              const hrefHash = item.href.includes('#') ? `#${item.href.split('#')[1]}` : '';
              const isActive = item.href === '/'
                ? pathname === '/' && !activeHash
                : pathname === '/' && activeHash === hrefHash;
              return (
                <Link
                  key={item.label}
                  href={item.href}
                  onClick={() => {
                    if (hrefHash) setActiveHash(hrefHash);
                  }}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    padding: '6px 8px',
                    borderRadius: 6,
                    fontSize: '0.8125rem',
                    fontWeight: isActive ? 500 : 400,
                    color: isActive ? '#ffffff' : 'var(--color-sidebar-text)',
                    background: isActive ? 'var(--color-accent)' : 'transparent',
                    textDecoration: 'none',
                    transition: 'background 120ms, color 120ms',
                    marginBottom: '2px',
                  }}
                  onMouseEnter={(e) => {
                    if (!isActive) {
                      (e.currentTarget as HTMLElement).style.background = '#18181b';
                      (e.currentTarget as HTMLElement).style.color = '#d4d4d8';
                    }
                  }}
                  onMouseLeave={(e) => {
                    if (!isActive) {
                      (e.currentTarget as HTMLElement).style.background = 'transparent';
                      (e.currentTarget as HTMLElement).style.color = 'var(--color-sidebar-text)';
                    }
                  }}
                >
                  {item.label}
                </Link>
              );
            })}
          </div>
        ))}
      </nav>

      {/* Footer */}
      <div
        style={{
          padding: '12px 16px',
          borderTop: '1px solid var(--color-sidebar-border)',
          flexShrink: 0,
        }}
      >
        <p style={{ fontSize: '0.6875rem', color: '#3f3f46', lineHeight: 1.4 }}>
          SimCLR + DINO
        </p>
        <p style={{ fontSize: '0.6875rem', color: '#27272a', marginTop: 2 }}>
          STL10 · EuroSAT · NIH · MVTec
        </p>
      </div>
    </aside>
  );
}
