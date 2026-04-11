import type { Metadata } from 'next';
import './globals.css';
import Sidebar from '@/components/Sidebar';
import Topbar from '@/components/Topbar';

export const metadata: Metadata = {
  title: 'UVR Dashboard — Universal Visual Representations',
  description:
    'Research dashboard for cross-domain self-supervised learning (SimCLR + DINO) across STL10, EuroSAT, NIH X-ray, and MVTec.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>
        {/* App shell: sidebar + main column */}
        <div
          style={{
            display: 'flex',
            height: '100vh',
            overflow: 'hidden',
          }}
        >
          {/* Fixed sidebar */}
          <Sidebar />

          {/* Main column: topbar + scrollable content */}
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              flex: 1,
              minWidth: 0,
              overflow: 'hidden',
            }}
          >
            <Topbar />
            <main
              style={{
                flex: 1,
                overflowY: 'auto',
                padding: '32px',
                background: '#fafafa',
              }}
            >
              {children}
            </main>
          </div>
        </div>
      </body>
    </html>
  );
}
