export default function Metric({ label, value }: { label: string; value: string | number }) {
    return (
        <div className="flex flex-col border-l-2 border-[var(--foreground)] pl-3 my-2">
            <span className="text-sm text-[var(--muted-text)] font-medium uppercase tracking-wider">{label}</span>
            <span className="text-2xl font-bold">{value}</span>
        </div>
    );
}
