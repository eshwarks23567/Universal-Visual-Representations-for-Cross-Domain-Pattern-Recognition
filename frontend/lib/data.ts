import fs from 'fs';
import path from 'path';

const artifactsDir = path.join(process.cwd(), '../artifacts');
const reportPath = path.join(process.cwd(), '../PROJECT_REPORT.md');

export function safeReadJson(relPath: string) {
  try {
    const fullPath = path.join(artifactsDir, relPath);
    if (!fs.existsSync(fullPath)) return null;
    const data = fs.readFileSync(fullPath, 'utf-8');
    return JSON.parse(data);
  } catch (e) {
    return null;
  }
}

export function safeReadImageBase64(relPath: string) {
  try {
    const fullPath = path.join(artifactsDir, relPath);
    if (!fs.existsSync(fullPath)) return null;
    const bitmap = fs.readFileSync(fullPath);
    return `data:image/png;base64,${Buffer.from(bitmap).toString('base64')}`;
  } catch (e) {
    return null;
  }
}

export function readReport() {
  try {
    if (!fs.existsSync(reportPath)) return null;
    return fs.readFileSync(reportPath, 'utf-8');
  } catch (e) {
    return null;
  }
}

export function getAllArtifactData() {
  return {
    week1DatasetSummary: safeReadJson('week1_dataset_summary.json'),
    week4CrossDomainTransfer: safeReadJson('week4/cross_domain_transfer.json'),
    week4InvarianceDiagnostics: safeReadJson('week4/invariance_diagnostics.json'),
    week5AblationPlanResults: safeReadJson('week5/ablation_plan_results.json'),
    week5EmbeddingGeometry: safeReadJson('week5/embedding_geometry.json'),
    images: {
      umapDomain: safeReadImageBase64('embeddings/umap_domain.png'),
      crossDomainTransferPlot: safeReadImageBase64('week4/cross_domain_transfer.png'),
      eigenspectrumPlot: safeReadImageBase64('week5/eigenspectrum.png')
    },
    report: readReport(),
  };
}
