interface SkeletonProps {
  className?: string;
  style?: React.CSSProperties;
}

export function Skeleton({ className = '', style }: SkeletonProps) {
  return (
    <div
      className={`skeleton ${className}`}
      style={style}
      aria-hidden="true"
    />
  );
}

export function SkeletonCard({ rows = 3 }: { rows?: number }) {
  return (
    <div className="card">
      <div className="card-header">
        <Skeleton style={{ width: '40%', height: '14px' }} />
        <Skeleton style={{ width: '56px', height: '20px' }} />
      </div>
      <div className="card-body flex flex-col gap-3">
        {Array.from({ length: rows }).map((_, i) => (
          <Skeleton
            key={i}
            style={{ width: `${80 - i * 10}%`, height: '12px' }}
          />
        ))}
      </div>
    </div>
  );
}

export function SkeletonChart({ height = 200 }: { height?: number }) {
  return (
    <div className="card">
      <div className="card-header">
        <Skeleton style={{ width: '35%', height: '14px' }} />
      </div>
      <div className="card-body">
        <Skeleton style={{ width: '100%', height: `${height}px` }} />
      </div>
    </div>
  );
}

export function SkeletonMetric() {
  return (
    <div className="card card-body flex flex-col gap-2">
      <Skeleton style={{ width: '60px', height: '10px' }} />
      <Skeleton style={{ width: '90px', height: '28px' }} />
      <Skeleton style={{ width: '80px', height: '10px' }} />
    </div>
  );
}
