import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
    title: 'Universal Visual Representations',
    description: 'Cross-domain SSL demo',
}

export default function RootLayout({
    children,
}: {
    children: React.ReactNode
}) {
    return (
        <html lang="en">
            <body className="min-h-screen bg-[var(--background)] p-8 md:p-12 max-w-7xl mx-auto">
                <header className="mb-12 border-b-2 border-black dark:border-white pb-6">
                    <h1 className="text-4xl font-extrabold tracking-tight mb-2">Learning Universal Visual Representations</h1>
                    <p className="text-lg text-[var(--muted-text)]">Cross-domain SSL demo for STL10, EuroSAT, NIH Chest X-ray, and MVTec AD.</p>
                </header>
                <main>{children}</main>
                <footer className="mt-16 border-t border-[var(--border-color)] pt-8 text-sm text-[var(--muted-text)]">
                    &copy; {new Date().getFullYear()} Universal Visual Representations Project. Generated via CLI backend.
                </footer>
            </body>
        </html>
    )
}
