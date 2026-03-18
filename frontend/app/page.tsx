import { getAllArtifactData } from '@/lib/data';
import SectionCard from '@/components/SectionCard';
import Metric from '@/components/Metric';

export const dynamic = 'force-dynamic';

function StatusBadge({ available }: { available: boolean }) {
    return (
        <span className={`inline-block text-xs font-mono px-2 py-0.5 border ${available ? 'border-black dark:border-white bg-[var(--foreground)] text-[var(--background)]' : 'border-[var(--border-color)] text-[var(--muted-text)]'}`}>
            {available ? 'READY' : 'PENDING'}
        </span>
    );
}

function JsonDisplay({ data }: { data: unknown }) {
    if (!data) return <Placeholder text="No data available. Run the corresponding script to generate output." />;
    return (
        <pre className="low-fi-code text-xs leading-tight whitespace-pre-wrap break-words">
            {JSON.stringify(data, null, 2)}
        </pre>
    );
}

function ImageDisplay({ src, alt }: { src: string | null; alt: string }) {
    if (!src) return <Placeholder text={`Image "${alt}" not generated yet. Run the corresponding script.`} />;
    return (
        <div className="mt-4 border border-[var(--border-color)] bg-white">
            <img src={src} alt={alt} className="max-w-full h-auto object-contain" />
        </div>
    );
}

function Placeholder({ text }: { text: string }) {
    return (
        <div className="text-[var(--muted-text)] text-sm border border-dashed border-[var(--border-color)] p-6 text-center">
            {text}
        </div>
    );
}

function PipelineStep({ step, command, status }: { step: string; command: string; status: 'done' | 'pending' }) {
    return (
        <div className="flex items-start gap-4 py-3 border-b border-[var(--border-color)] last:border-b-0">
            <div className="flex-shrink-0 mt-0.5">
                <StatusBadge available={status === 'done'} />
            </div>
            <div className="flex-1 min-w-0">
                <div className="font-medium text-sm mb-1">{step}</div>
                <code className="text-xs text-[var(--muted-text)] break-all">{command}</code>
            </div>
        </div>
    );
}

export default function Dashboard() {
    const data = getAllArtifactData();

    const pipelineSteps = [
        { step: 'Week 1: Dataset Audit', command: 'python scripts/week1_data_audit.py --config configs/base.yaml', status: data.week1DatasetSummary ? 'done' as const : 'pending' as const },
        { step: 'Week 2: SimCLR Training', command: 'python scripts/week2_train_simclr.py --config configs/base.yaml', status: 'pending' as const },
        { step: 'Week 2: Linear Probe', command: 'python scripts/week2_linear_probe.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week2_simclr_encoder.pt', status: 'pending' as const },
        { step: 'Week 3: DINO Training', command: 'python scripts/week3_train_dino.py --config configs/base.yaml', status: 'pending' as const },
        { step: 'Week 3: Evaluate Embeddings', command: 'python scripts/evaluate_embeddings.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt', status: data.images.umapDomain ? 'done' as const : 'pending' as const },
        { step: 'Week 4: Cross-Domain Transfer', command: 'python scripts/week4_cross_domain_transfer.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt', status: data.week4CrossDomainTransfer ? 'done' as const : 'pending' as const },
        { step: 'Week 4: Invariance Diagnostics', command: 'python scripts/week4_invariance_diagnostics.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt', status: data.week4InvarianceDiagnostics ? 'done' as const : 'pending' as const },
        { step: 'Week 5: Ablation Runner', command: 'python scripts/week5_ablation_runner.py --config configs/base.yaml', status: data.week5AblationPlanResults ? 'done' as const : 'pending' as const },
        { step: 'Week 5: Embedding Geometry', command: 'python scripts/week5_embedding_geometry.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt', status: data.week5EmbeddingGeometry ? 'done' as const : 'pending' as const },
        { step: 'Week 6: Generate Report', command: 'python scripts/week6_generate_report.py --config configs/base.yaml', status: data.report ? 'done' as const : 'pending' as const },
    ];

    const completedCount = pipelineSteps.filter(s => s.status === 'done').length;
    const totalCount = pipelineSteps.length;

    return (
        <div className="flex flex-col gap-8">

            {/* Pipeline Progress Overview */}
            <SectionCard title="Pipeline Status">
                <div className="flex items-center gap-6 mb-6">
                    <Metric label="Completed" value={`${completedCount} / ${totalCount}`} />
                    <div className="flex-1">
                        <div className="w-full bg-gray-200 dark:bg-gray-800 h-2">
                            <div
                                className="bg-[var(--foreground)] h-2 transition-all"
                                style={{ width: `${(completedCount / totalCount) * 100}%` }}
                            />
                        </div>
                    </div>
                </div>
                <div className="flex flex-col">
                    {pipelineSteps.map((s, i) => (
                        <PipelineStep key={i} step={s.step} command={s.command} status={s.status} />
                    ))}
                </div>
            </SectionCard>

            {/* Week 1 + Week 2/3 Side by Side */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <SectionCard title="Week 1: Dataset Audit" actions={<StatusBadge available={!!data.week1DatasetSummary} />}>
                    <JsonDisplay data={data.week1DatasetSummary} />
                </SectionCard>

                <SectionCard title="Week 2/3: Embedding Status" actions={<StatusBadge available={!!data.images.umapDomain} />}>
                    {data.images.umapDomain ? (
                        <div className="flex flex-col h-full justify-between">
                            <div className="grid grid-cols-2 gap-4 mb-4">
                                <Metric label="Embeddings" value="Generated" />
                                <Metric label="UMAP" value="Available" />
                            </div>
                            <p className="text-sm text-[var(--muted-text)] leading-relaxed">
                                Embeddings generated across all four domains. View the UMAP visualization below.
                            </p>
                        </div>
                    ) : (
                        <Placeholder text="Run training and evaluation scripts to generate embeddings." />
                    )}
                </SectionCard>
            </div>

            {/* UMAP */}
            <SectionCard title="UMAP Domain Visualization" actions={<StatusBadge available={!!data.images.umapDomain} />}>
                <ImageDisplay src={data.images.umapDomain} alt="UMAP Visualization" />
            </SectionCard>

            {/* Week 4 */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <SectionCard title="Week 4: Cross-Domain Transfer" actions={<StatusBadge available={!!data.week4CrossDomainTransfer} />}>
                    <JsonDisplay data={data.week4CrossDomainTransfer} />
                    <ImageDisplay src={data.images.crossDomainTransferPlot} alt="Cross-Domain Transfer Matrix" />
                </SectionCard>

                <SectionCard title="Week 4: Invariance Diagnostics" actions={<StatusBadge available={!!data.week4InvarianceDiagnostics} />}>
                    <JsonDisplay data={data.week4InvarianceDiagnostics} />
                </SectionCard>
            </div>

            {/* Week 5 */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <SectionCard title="Week 5: Ablation Results" actions={<StatusBadge available={!!data.week5AblationPlanResults} />}>
                    <JsonDisplay data={data.week5AblationPlanResults} />
                </SectionCard>

                <SectionCard title="Week 5: Embedding Geometry" actions={<StatusBadge available={!!data.week5EmbeddingGeometry} />}>
                    <JsonDisplay data={data.week5EmbeddingGeometry} />
                    <ImageDisplay src={data.images.eigenspectrumPlot} alt="Eigenspectrum" />
                </SectionCard>
            </div>

            {/* Week 6 */}
            <SectionCard title="Week 6: Final Report" actions={<StatusBadge available={!!data.report} />}>
                {data.report ? (
                    <pre className="low-fi-code whitespace-pre-wrap text-sm" style={{ maxHeight: '600px', overflowY: 'auto' }}>
                        {data.report.substring(0, 4000)}{data.report.length > 4000 ? '\n\n... [TRUNCATED]' : ''}
                    </pre>
                ) : (
                    <Placeholder text="Run: python scripts/week6_generate_report.py --config configs/base.yaml" />
                )}
            </SectionCard>

            {/* Getting Started */}
            <SectionCard title="Getting Started">
                <div className="flex flex-col gap-4 text-sm">
                    <div>
                        <h3 className="font-semibold text-base mb-2">Prerequisites</h3>
                        <pre className="low-fi-code text-xs">pip install -r requirements.txt</pre>
                    </div>
                    <div>
                        <h3 className="font-semibold text-base mb-2">Configure Datasets</h3>
                        <p className="text-[var(--muted-text)] mb-2">
                            Edit <code className="text-xs bg-gray-100 dark:bg-gray-800 px-1.5 py-0.5">configs/base.yaml</code> and set the paths for all four domains:
                            STL10, EuroSAT, NIH Chest X-ray, and MVTec AD.
                        </p>
                    </div>
                    <div>
                        <h3 className="font-semibold text-base mb-2">Run the Full Pipeline</h3>
                        <pre className="low-fi-code text-xs leading-relaxed">
                            {`# Week 1 - Dataset Audit
python scripts/week1_data_audit.py --config configs/base.yaml

# Week 2 - SimCLR Pre-training + Linear Probe
python scripts/week2_train_simclr.py --config configs/base.yaml
python scripts/week2_linear_probe.py --config configs/base.yaml \\
  --checkpoint artifacts/checkpoints/week2_simclr_encoder.pt

# Week 3 - DINO Training + Embedding Evaluation
python scripts/week3_train_dino.py --config configs/base.yaml
python scripts/evaluate_embeddings.py --config configs/base.yaml \\
  --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt

# Week 4 - Cross-Domain Transfer + Invariance
python scripts/week4_cross_domain_transfer.py --config configs/base.yaml \\
  --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt
python scripts/week4_invariance_diagnostics.py --config configs/base.yaml \\
  --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt

# Week 5 - Ablation + Geometry
python scripts/week5_ablation_runner.py --config configs/base.yaml
python scripts/week5_embedding_geometry.py --config configs/base.yaml \\
  --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt

# Week 6 - Final Report
python scripts/week6_generate_report.py --config configs/base.yaml`}
                        </pre>
                    </div>
                </div>
            </SectionCard>

        </div>
    );
}
