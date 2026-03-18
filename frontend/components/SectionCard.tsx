export default function SectionCard({ title, children, actions }: { title: string; children: React.ReactNode, actions?: React.ReactNode }) {
    return (
        <section className="low-fi-card flex flex-col gap-4">
            <div className="flex justify-between items-center border-b border-[var(--border-color)] pb-3 mb-2">
                <h2 className="text-xl font-semibold m-0">{title}</h2>
                {actions && <div className="text-sm">{actions}</div>}
            </div>
            <div className="flex-1">
                {children}
            </div>
        </section>
    );
}
