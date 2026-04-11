import fs from 'fs';
import path from 'path';

const artifactsDir = path.join(process.cwd(), '../artifacts');
const reportPath = path.join(process.cwd(), '../PROJECT_REPORT.md');

// ─── Domain Types ──────────────────────────────────────────────────────────

export interface DatasetDomainInfo {
  count?: number;
  total?: number;
  found?: boolean;
  path?: string;
  [key: string]: unknown;
}

export type Week1DatasetSummary = Record<string, DatasetDomainInfo>;

export interface TransferMatrix {
  domains?: string[];
  /** Preferred: {source: {target: accuracy}} */
  matrix?: Record<string, Record<string, number>>;
  /** Fallback key some scripts use */
  transfer_matrix?: Record<string, Record<string, number>> | number[][];
  mean_transfer_accuracy?: number;
  [key: string]: unknown;
}

export interface InvarianceDiagnostics {
  domain_probe_accuracy?: number;
  silhouette_by_domain?: Record<string, number>;
  centroid_distance_matrix?: Record<string, Record<string, number>>;
  [key: string]: unknown;
}

export interface EmbeddingGeometry {
  embedding_dim?: number;
  n_samples?: number;
  sample_count?: number;
  explained_variance_top10?: number[];
  top10_explained_variance?: number | number[];
  participation_ratio?: number;
  participation_ratio_dimension?: number;
  isotropy_ratio?: number;
  [key: string]: unknown;
}

export interface AblationRun {
  name?: string;
  status?: string;
  config?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface CheckpointStatus {
  simclr: boolean;
  dino: boolean;
}

export interface ArtifactImages {
  umapDomain: string | null;
  crossDomainTransferPlot: string | null;
  eigenspectrumPlot: string | null;
}

export interface ArtifactData {
  week1DatasetSummary: Week1DatasetSummary | null;
  week4CrossDomainTransfer: TransferMatrix | null;
  week4InvarianceDiagnostics: InvarianceDiagnostics | null;
  week5AblationPlanResults: AblationRun[] | null;
  week5EmbeddingGeometry: EmbeddingGeometry | null;
  checkpoints: CheckpointStatus;
  images: ArtifactImages;
  report: string | null;
}

// ─── Readers ───────────────────────────────────────────────────────────────

export function safeReadJson<T = unknown>(relPath: string): T | null {
  try {
    const fullPath = path.join(artifactsDir, relPath);
    if (!fs.existsSync(fullPath)) return null;
    return JSON.parse(fs.readFileSync(fullPath, 'utf-8')) as T;
  } catch {
    return null;
  }
}

export function safeReadImageBase64(relPath: string): string | null {
  try {
    const fullPath = path.join(artifactsDir, relPath);
    if (!fs.existsSync(fullPath)) return null;
    const ext = path.extname(relPath).slice(1).toLowerCase();
    const mime = ext === 'jpg' ? 'jpeg' : ext;
    const bitmap = fs.readFileSync(fullPath);
    return `data:image/${mime};base64,${Buffer.from(bitmap).toString('base64')}`;
  } catch {
    return null;
  }
}

export function checkArtifactExists(relPath: string): boolean {
  try {
    return fs.existsSync(path.join(artifactsDir, relPath));
  } catch {
    return false;
  }
}

export function readReport(): string | null {
  try {
    if (!fs.existsSync(reportPath)) return null;
    return fs.readFileSync(reportPath, 'utf-8');
  } catch {
    return null;
  }
}

function normalizeTransferMatrix(raw: TransferMatrix | null): TransferMatrix | null {
  if (!raw) return null;

  const domains = raw.domains ?? [];
  const tm = raw.transfer_matrix;

  if (Array.isArray(tm) && domains.length > 0) {
    const mapped: Record<string, Record<string, number>> = {};
    domains.forEach((src, i) => {
      mapped[src] = {};
      domains.forEach((tgt, j) => {
        const v = tm?.[i]?.[j];
        mapped[src][tgt] = typeof v === 'number' ? v : 0;
      });
    });
    return { ...raw, matrix: mapped };
  }

  return raw;
}

function normalizeEmbeddingGeometry(raw: EmbeddingGeometry | null): EmbeddingGeometry | null {
  if (!raw) return null;

  const nSamples = raw.n_samples ?? raw.sample_count;
  const participation = raw.participation_ratio ?? raw.participation_ratio_dimension;

  let top10: number[] | undefined = raw.explained_variance_top10;
  if (!top10) {
    const fallback = raw.top10_explained_variance;
    if (Array.isArray(fallback)) top10 = fallback;
  }

  return {
    ...raw,
    n_samples: typeof nSamples === 'number' ? nSamples : undefined,
    participation_ratio: typeof participation === 'number' ? participation : undefined,
    explained_variance_top10: top10,
  };
}

// ─── Main aggregator ───────────────────────────────────────────────────────

export function getAllArtifactData(): ArtifactData {
  const rawTransfer = safeReadJson<TransferMatrix>('week4/cross_domain_transfer.json');
  const rawGeometry = safeReadJson<EmbeddingGeometry>('week5/embedding_geometry.json');

  return {
    week1DatasetSummary: safeReadJson<Week1DatasetSummary>('week1_dataset_summary.json'),
    week4CrossDomainTransfer: normalizeTransferMatrix(rawTransfer),
    week4InvarianceDiagnostics: safeReadJson<InvarianceDiagnostics>('week4/invariance_diagnostics.json'),
    week5AblationPlanResults: safeReadJson<AblationRun[]>('week5/ablation_plan_results.json'),
    week5EmbeddingGeometry: normalizeEmbeddingGeometry(rawGeometry),
    checkpoints: {
      simclr: checkArtifactExists('checkpoints/week2_simclr_encoder.pt'),
      dino: checkArtifactExists('checkpoints/week3_dino_student_encoder.pt'),
    },
    images: {
      umapDomain: safeReadImageBase64('embeddings/umap_domain.png'),
      crossDomainTransferPlot: safeReadImageBase64('week4/cross_domain_transfer.png'),
      eigenspectrumPlot: safeReadImageBase64('week5/eigenspectrum.png'),
    },
    report: readReport(),
  };
}

// ─── Derived helpers ───────────────────────────────────────────────────────

export function deriveCompletionSteps(data: ArtifactData) {
  return [
    {
      week: 1,
      label: 'Dataset Audit',
      description: 'Image count validation across all 4 domains',
      command: 'python scripts/week1_data_audit.py',
      done: !!data.week1DatasetSummary,
    },
    {
      week: 2,
      label: 'SimCLR Pre-training',
      description: 'Contrastive self-supervised training with NT-Xent loss',
      command: 'python scripts/week2_train_simclr.py',
      done: data.checkpoints.simclr,
    },
    {
      week: 2,
      label: 'Linear Probe',
      description: 'Domain classification probe on frozen SimCLR features',
      command: 'python scripts/week2_linear_probe.py',
      done: data.checkpoints.simclr,
    },
    {
      week: 3,
      label: 'DINO Training',
      description: 'Self-distillation with Vision Transformer teacher-student',
      command: 'python scripts/week3_train_dino.py',
      done: data.checkpoints.dino,
    },
    {
      week: 3,
      label: 'Embedding Evaluation',
      description: 'UMAP projection and domain probe accuracy',
      command: 'python scripts/evaluate_embeddings.py',
      done: !!data.images.umapDomain,
    },
    {
      week: 4,
      label: 'Cross-Domain Transfer',
      description: 'Source → target accuracy matrix across all domain pairs',
      command: 'python scripts/week4_cross_domain_transfer.py',
      done: !!data.week4CrossDomainTransfer,
    },
    {
      week: 4,
      label: 'Invariance Diagnostics',
      description: 'Domain probe accuracy, centroid distances, silhouette',
      command: 'python scripts/week4_invariance_diagnostics.py',
      done: !!data.week4InvarianceDiagnostics,
    },
    {
      week: 5,
      label: 'Ablation Study',
      description: 'SimCLR vs DINO, ResNet50 vs ViT-S configurations',
      command: 'python scripts/week5_ablation_runner.py',
      done: !!data.week5AblationPlanResults,
    },
    {
      week: 5,
      label: 'Embedding Geometry',
      description: 'Eigenspectrum, participation ratio, isotropy',
      command: 'python scripts/week5_embedding_geometry.py',
      done: !!data.week5EmbeddingGeometry,
    },
    {
      week: 6,
      label: 'Final Report',
      description: 'Aggregated research report with all findings',
      command: 'python scripts/week6_generate_report.py',
      done: !!data.report,
    },
  ] as const;
}

export type PipelineStep = ReturnType<typeof deriveCompletionSteps>[number];
