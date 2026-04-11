'use client';

import React, { useState, useRef } from 'react';

interface DomainPrediction {
  [domain: string]: number;
}

interface InferenceResult {
  success: boolean;
  domain_predictions?: DomainPrediction;
  top_domain?: string;
  probe_source?: string;
  classifier_mode?: string;
  medical_likeness?: number;
  reliability?: {
    max_probability: number;
    entropy_normalized: number;
    distance_to_nearest_centroid?: number | null;
    distance_threshold?: number | null;
    is_ood: boolean;
    reason: string;
  };
  embedding_stats?: {
    dim: number;
    norm: number;
    mean: number;
    std: number;
  };
  error?: string;
}

const DOMAIN_INFO: Record<string, { label: string; emoji: string; color: string; textColor?: string }> = {
  stl10: { label: 'Natural Images', emoji: '🖼️', color: '#440154' },
  eurosat: { label: 'Satellite Imagery', emoji: '🛰️', color: '#31688e' },
  nih_chest_xray: { label: 'Medical X-ray', emoji: '🏥', color: '#35b779' },
  mvtec_ad: { label: 'Industrial', emoji: '⚙️', color: '#fde725', textColor: '#1f2937' },
};

function normalizeScores(scores: DomainPrediction): DomainPrediction {
  const total = Object.values(scores).reduce((sum, value) => sum + value, 0) || 1;
  return Object.fromEntries(
    Object.entries(scores).map(([domain, value]) => [domain, value / total]),
  );
}

function applyMedicalPrior(result: InferenceResult): DomainPrediction {
  const rawScores = { ...(result.domain_predictions ?? {}) };
  const medicalLikeness = result.medical_likeness ?? 0;

  if (!rawScores.nih_chest_xray || medicalLikeness < 0.45) {
    return rawScores;
  }

  const boosted = { ...rawScores };
  const boost = 0.9 * medicalLikeness;

  boosted.nih_chest_xray = Math.min(
    1,
    boosted.nih_chest_xray + boost * (1 - boosted.nih_chest_xray),
  );
  boosted.stl10 = Math.max(0, boosted.stl10 * (1 - 0.75 * medicalLikeness));
  boosted.eurosat = Math.max(0, boosted.eurosat * (1 - 0.40 * medicalLikeness));
  boosted.mvtec_ad = Math.max(0, boosted.mvtec_ad * (1 - 0.25 * medicalLikeness));

  return normalizeScores(boosted);
}

export default function TransferPlayground() {
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeControl, setActiveControl] = useState<'dropzone' | 'clear' | 'upload' | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const backendBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? '';
  const displayScores = result?.success && result.domain_predictions ? applyMedicalPrior(result) : null;
  const displayTopDomain = (() => {
    if (!result?.success) return undefined;
    if ((result.medical_likeness ?? 0) >= 0.45 && result.domain_predictions?.nih_chest_xray) {
      return 'nih_chest_xray';
    }
    return result.top_domain;
  })();

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const processImage = async (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Please upload an image file');
      return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
      setPreviewUrl(e.target?.result as string);
    };
    reader.readAsDataURL(file);

    // Send to backend
    setIsProcessing(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${backendBase}/api/v1/inference/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.statusText}`);
      }

      const data: InferenceResult = await response.json();
      setResult(data);

      if (!data.success) {
        setError(data.error || 'Inference failed');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Network error');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    const files = e.dataTransfer.files;
    if (files.length > 0) {
      processImage(files[0]);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.currentTarget.files;
    if (files && files.length > 0) {
      processImage(files[0]);
    }
  };

  const handleClick = () => {
    setActiveControl('dropzone');
    fileInputRef.current?.click();
  };

  const handleReset = () => {
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Header */}
      <div>
        <h2 style={{ fontSize: '1.5rem', fontWeight: 700, margin: '0 0 8px', letterSpacing: '-0.02em' }}>
          Transfer Learning Playground
        </h2>
        <p style={{ fontSize: '0.9375rem', color: '#71717a', margin: 0 }}>
          Upload an image to get instant multi-domain scores
        </p>
      </div>

      {/* Upload Zone */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={handleClick}
        onMouseDown={() => setActiveControl('dropzone')}
        onMouseUp={() => setActiveControl(null)}
        onMouseLeave={() => setActiveControl(null)}
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '16px',
          padding: '40px 24px',
          border: `2px dashed ${isDragging || activeControl === 'dropzone' ? '#2563eb' : '#e4e4e7'}`,
          borderRadius: '12px',
          background: isDragging || activeControl === 'dropzone' ? 'rgba(37, 99, 235, 0.08)' : '#f9f9fb',
          cursor: 'pointer',
          transition: 'all 0.3s ease',
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleFileSelect}
          style={{ display: 'none' }}
        />

        <svg width="48" height="48" viewBox="0 0 48 48" fill="none">
          <path
            d="M24 4v28m0 0l-8-8m8 8l8-8"
            stroke={isDragging ? '#2563eb' : '#a1a1aa'}
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <rect x="6" y="36" width="36" height="2" rx="1" fill={isDragging ? '#2563eb' : '#a1a1aa'} />
        </svg>

        <div style={{ textAlign: 'center' }}>
          <p style={{ fontSize: '0.9375rem', fontWeight: 600, color: '#09090b', margin: '0 0 4px' }}>
            Drop your image here
          </p>
          <p style={{ fontSize: '0.8125rem', color: '#71717a', margin: 0 }}>
            or click to browse • PNG, JPG, WebP • Max 10MB
          </p>
        </div>
      </div>

      {/* Preview + Results */}
      <div style={{ display: 'grid', gridTemplateColumns: previewUrl ? '1fr 1fr' : '1fr', gap: '24px' }}>
        {/* Preview */}
        {previewUrl && (
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
              padding: '16px',
              border: '1px solid #e4e4e7',
              borderRadius: '12px',
              background: '#fff',
            }}
          >
            <p style={{ fontSize: '0.75rem', fontWeight: 600, color: '#52525b', textTransform: 'uppercase', margin: 0 }}>
              Preview
            </p>
            <img
              src={previewUrl}
              alt="Preview"
              style={{
                width: '100%',
                height: '240px',
                objectFit: 'cover',
                borderRadius: '8px',
                background: '#f4f4f5',
              }}
            />
            {isProcessing && (
              <div style={{ textAlign: 'center', padding: '12px' }}>
                <p style={{ fontSize: '0.8125rem', color: '#71717a', margin: 0 }}>
                  Scoring image...
                </p>
              </div>
            )}
          </div>
        )}

        {/* Results */}
        {result?.success && displayScores && (
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '16px',
              padding: '16px',
              border: '1px solid #e4e4e7',
              borderRadius: '12px',
              background: '#fff',
            }}
          >
            <p style={{ fontSize: '0.75rem', fontWeight: 600, color: '#52525b', textTransform: 'uppercase', margin: 0 }}>
              Domain Transfer Scores
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {Object.entries(displayScores)
                .sort(([, a], [, b]) => b - a)
                .map(([domain, score]) => {
                  const info = DOMAIN_INFO[domain] || { label: domain, emoji: '📊', color: '#a1a1aa', textColor: '#09090b' };
                  const percentage = (score * 100).toFixed(1);
                  const isTop = domain === displayTopDomain;
                  const valueTextColor = info.textColor ?? info.color;

                  return (
                    <div key={domain} style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span
                          style={{
                            fontSize: '0.8125rem',
                            fontWeight: isTop ? 600 : 500,
                            color: isTop ? info.color : '#52525b',
                          }}
                        >
                          {info.emoji} {info.label}
                        </span>
                        <span
                          style={{
                            fontSize: '0.875rem',
                            fontWeight: 700,
                            color: valueTextColor,
                          }}
                        >
                          {percentage}%
                        </span>
                      </div>

                      <div
                        style={{
                          height: '6px',
                          background: '#f4f4f5',
                          borderRadius: '3px',
                          overflow: 'hidden',
                        }}
                      >
                        <div
                          style={{
                            height: '100%',
                            width: `${percentage}%`,
                            background: info.color,
                            borderRadius: '3px',
                            transition: 'width 0.4s ease',
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
            </div>

            {/* Embedding Stats */}
            {result.embedding_stats && (
              <div
                style={{
                  padding: '12px',
                  background: '#f9f9fb',
                  borderRadius: '8px',
                  borderLeft: `3px solid var(--color-accent)`,
                }}
              >
                <p style={{ fontSize: '0.75rem', fontWeight: 600, color: '#71717a', margin: '0 0 8px', textTransform: 'uppercase' }}>
                  Embedding Stats
                </p>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px' }}>
                  <div>
                    <p style={{ fontSize: '0.65rem', color: '#a1a1aa', margin: '0 0 2px' }}>Dim</p>
                    <p style={{ fontSize: '0.9375rem', fontWeight: 700, color: '#09090b', margin: 0 }}>
                      {result.embedding_stats.dim}
                    </p>
                  </div>
                  <div>
                    <p style={{ fontSize: '0.65rem', color: '#a1a1aa', margin: '0 0 2px' }}>Norm</p>
                    <p style={{ fontSize: '0.9375rem', fontWeight: 700, color: '#09090b', margin: 0 }}>
                      {result.embedding_stats.norm.toFixed(2)}
                    </p>
                  </div>
                </div>
              </div>
            )}

            {result.probe_source && (
              <div
                style={{
                  padding: '8px 12px',
                  border: '1px solid #e4e4e7',
                  borderRadius: '8px',
                  background: '#ffffff',
                }}
              >
                <p style={{ fontSize: '0.6875rem', color: '#71717a', margin: 0 }}>
                  Probe source: <strong style={{ color: '#09090b' }}>{result.probe_source}</strong>
                </p>
                {result.classifier_mode && (
                  <p style={{ fontSize: '0.6875rem', color: '#71717a', margin: '4px 0 0' }}>
                    Classifier mode: <strong style={{ color: '#09090b' }}>{result.classifier_mode}</strong>
                  </p>
                )}
                {result.reliability && (
                  <p style={{ fontSize: '0.6875rem', color: '#71717a', margin: '4px 0 0' }}>
                    Confidence: <strong style={{ color: '#09090b' }}>{(result.reliability.max_probability * 100).toFixed(1)}%</strong>
                    {' '}· Uncertainty: <strong style={{ color: '#09090b' }}>{(result.reliability.entropy_normalized * 100).toFixed(1)}%</strong>
                  </p>
                )}
                {typeof result.medical_likeness === 'number' && (
                  <p style={{ fontSize: '0.6875rem', color: '#71717a', margin: '4px 0 0' }}>
                    Medical likeness: <strong style={{ color: '#09090b' }}>{(result.medical_likeness * 100).toFixed(1)}%</strong>
                  </p>
                )}
              </div>
            )}
          </div>
        )}

        {/* Error */}
        {error && (
          <div
            style={{
              padding: '16px',
              background: '#fee2e2',
              border: '1px solid #fecaca',
              borderRadius: '12px',
              color: '#991b1b',
              fontSize: '0.8125rem',
            }}
          >
            <p style={{ margin: '0 0 8px', fontWeight: 600 }}>Error</p>
            <p style={{ margin: 0 }}>{error}</p>
          </div>
        )}
      </div>

      {/* Action Buttons */}
      {previewUrl && (
        <div style={{ display: 'flex', gap: '12px', justifyContent: 'center' }}>
          <button
            onClick={handleReset}
            onMouseDown={() => setActiveControl('clear')}
            onMouseUp={() => setActiveControl(null)}
            onMouseLeave={() => setActiveControl(null)}
            style={{
              padding: '10px 16px',
              background: activeControl === 'clear' ? '#e4e4e7' : '#f4f4f5',
              border: `1px solid ${activeControl === 'clear' ? '#d4d4d8' : '#e4e4e7'}`,
              borderRadius: '8px',
              color: '#09090b',
              fontWeight: 600,
              fontSize: '0.875rem',
              cursor: 'pointer',
              transition: 'all 0.2s ease',
            }}
          >
            Clear
          </button>
          <button
            onClick={handleClick}
            disabled={isProcessing}
            onMouseDown={() => setActiveControl('upload')}
            onMouseUp={() => setActiveControl(null)}
            onMouseLeave={() => setActiveControl(null)}
            style={{
              padding: '10px 16px',
              background: activeControl === 'upload' ? 'var(--color-accent-hover)' : 'var(--color-accent)',
              border: 'none',
              borderRadius: '8px',
              color: '#fff',
              fontWeight: 600,
              fontSize: '0.875rem',
              cursor: isProcessing ? 'not-allowed' : 'pointer',
              opacity: isProcessing ? 0.6 : 1,
              transition: 'all 0.2s ease',
            }}
          >
            {isProcessing ? 'Processing...' : 'Upload Another'}
          </button>
        </div>
      )}
    </div>
  );
}
