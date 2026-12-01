import { useEffect, useState } from 'react';

// Interactive real-data explorer showing ACTUAL captured validation tokens
// and learned [n_heads, n_layers] depth attention heatmaps from our runs
// (Qwen3-8B Phase A and 12L / 512d Phase B). Zero fabricated prompts.

type ModelKey = 'qwen3_8b' | 'phase_b_12l';

interface RoutingExample {
  kind: 'rescued' | 'agreed';
  context: string;
  focus_token: string;
  target_token: string;
  routed_pred: string;
  per_layer_preds: string[];
  layer_indices: number[];
  weights: number[][]; // [n_heads][n_layers]
}

interface LayerAttnData {
  real_routing_examples: Record<ModelKey, RoutingExample[]>;
}

function fmtTok(t: string): string {
  if (t === ' ') return '␣';
  return t.replace(/ /g, '·');
}

export default function RealRoutingExplorer() {
  const [data, setData] = useState<LayerAttnData | null>(null);
  const [modelKey, setModelKey] = useState<ModelKey>('qwen3_8b');
  const [exIdx, setExIdx] = useState(0);
  const [hoverHead, setHoverHead] = useState<number | null>(null);

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => setData(d))
      .catch(() => {});
  }, []);

  if (!data || !data.real_routing_examples) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading captured routing examples...
      </div>
    );
  }

  const examples = data.real_routing_examples[modelKey] ?? [];
  const ex = examples[Math.min(exIdx, Math.max(0, examples.length - 1))];
  if (!ex) return null;

  const nHeads = ex.weights.length;
  const nLayers = ex.layer_indices.length;

  // Mean attention weight across heads for each layer
  const meanByLayer = ex.layer_indices.map(
    (_, lIdx) => ex.weights.reduce((acc, row) => acc + row[lIdx], 0) / nHeads,
  );

  const activeRow = hoverHead !== null ? ex.weights[hoverHead] : meanByLayer;

  // Heatmap geometry: columns = heads (0..nHeads-1), rows = layers (top = final L, bottom = oldest)
  const W = 740;
  const left = 64;
  const right = 16;
  const top = 26;
  const cellW = (W - left - right) / nHeads;
  const cellH = nLayers <= 4 ? 32 : 22;
  const H = top + nLayers * cellH + 34;

  return (
    <div>
      {/* Model & real-example selectors */}
      <div className="viz-controls" style={{ justifyContent: 'space-between', marginBottom: '0.75rem' }}>
        <div className="segmented" role="group" aria-label="Trained model">
          <button
            type="button"
            aria-pressed={modelKey === 'qwen3_8b'}
            onClick={() => {
              setModelKey('qwen3_8b');
              setExIdx(0);
              setHoverHead(null);
            }}
          >
            Qwen3-8B (32h × 8L)
          </button>
          <button
            type="button"
            aria-pressed={modelKey === 'phase_b_12l'}
            onClick={() => {
              setModelKey('phase_b_12l');
              setExIdx(0);
              setHoverHead(null);
            }}
          >
            Phase B 12L (16h × 4L)
          </button>
        </div>

        <div className="segmented" role="group" aria-label="Captured validation token">
          {examples.map((item, i) => (
            <button
              key={`${modelKey}-${i}`}
              type="button"
              aria-pressed={i === exIdx}
              onClick={() => {
                setExIdx(i);
                setHoverHead(null);
              }}
            >
              {item.kind === 'rescued' ? `Rescued #${i + 1}` : `Agreed #${i + 1}`}
            </button>
          ))}
        </div>
      </div>

      {/* Real validation context & predictions */}
      <div
        style={{
          padding: '0.65rem 0.85rem',
          marginBottom: '0.7rem',
          borderRadius: 8,
          background: 'var(--surface)',
          border: '1px solid var(--grid)',
          fontFamily: 'var(--mono)',
          fontSize: '0.83rem',
          display: 'flex',
          flexDirection: 'column',
          gap: '0.45rem',
        }}
      >
        <div style={{ lineHeight: 1.45, color: 'var(--muted)', overflowX: 'auto', whiteSpace: 'nowrap' }}>
          <span>…{ex.context}</span>
          <span
            style={{
              marginLeft: '0.4rem',
              color: 'var(--c3)',
              fontWeight: 700,
              background: 'color-mix(in srgb, var(--c3) 18%, transparent)',
              padding: '0.08rem 0.35rem',
              borderRadius: 4,
            }}
          >
            target: {fmtTok(ex.target_token)}
          </span>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '0.35rem 0.9rem',
            fontFamily: 'var(--sans)',
            fontSize: '0.8rem',
            fontVariantNumeric: 'tabular-nums',
          }}
        >
          <span>
            <span style={{ color: 'var(--muted)' }}>Final layer L{ex.layer_indices.at(-1)} solo: </span>
            <code style={{ color: ex.per_layer_preds.at(-1) === ex.target_token ? 'var(--c3)' : 'var(--c1)' }}>
              {fmtTok(ex.per_layer_preds.at(-1) ?? '')}
            </code>
          </span>
          <span>
            <span style={{ color: 'var(--muted)' }}>Multi-head routed: </span>
            <code style={{ color: ex.routed_pred === ex.target_token ? 'var(--c3)' : 'var(--c1)' }}>
              {fmtTok(ex.routed_pred)}
            </code>
          </span>
          <span style={{ color: 'var(--muted)' }}>
            {hoverHead !== null ? `Head ${hoverHead} weights` : 'Mean weights across heads'}
          </span>
        </div>
      </div>

      {/* Real [n_layers x n_heads] depth attention heatmap */}
      <div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
          <text
            x={left}
            y={15}
            fill="var(--muted)"
            style={{ font: '500 11px var(--sans)' }}
          >
            Columns = individual channel-slice heads (h0..h{nHeads - 1}) · hover any column to inspect head weights
          </text>

          {/* Render layers top (newest L) -> bottom (oldest L-N+1) */}
          {[...ex.layer_indices].reverse().map((layerNum, rowIdx) => {
            const lIdx = nLayers - 1 - rowIdx;
            const y = top + rowIdx * cellH;
            const soloPred = ex.per_layer_preds[lIdx];
            const soloRight = soloPred === ex.target_token;

            return (
              <g key={`row-${layerNum}`}>
                <text
                  x={left - 8}
                  y={y + cellH / 2}
                  textAnchor="end"
                  dominantBaseline="middle"
                  fill={soloRight ? 'var(--c3)' : 'var(--muted)'}
                  style={{ font: `${soloRight ? 650 : 500} 11px var(--mono)` }}
                >
                  L{layerNum}
                </text>

                {ex.weights.map((headRow, hIdx) => {
                  const w = headRow[lIdx];
                  const isHov = hoverHead === hIdx;
                  return (
                    <rect
                      key={`c-${lIdx}-${hIdx}`}
                      x={left + hIdx * cellW + 1}
                      y={y + 1}
                      width={Math.max(2, cellW - 2)}
                      height={cellH - 2}
                      rx={3}
                      fill={lIdx === nLayers - 1 ? 'var(--c2)' : 'var(--c1)'}
                      fillOpacity={0.07 + Math.pow(w, 0.65) * 0.91}
                      stroke={isHov ? 'var(--ink)' : 'none'}
                      strokeWidth={isHov ? 1.2 : 0}
                      style={{ cursor: 'pointer' }}
                      onMouseEnter={() => setHoverHead(hIdx)}
                      onMouseLeave={() => setHoverHead(null)}
                    />
                  );
                })}
              </g>
            );
          })}

          {/* Bottom head index ticks */}
          {ex.weights.map((_, hIdx) => {
            if (nHeads > 16 && hIdx % 4 !== 0 && hIdx !== nHeads - 1) return null;
            return (
              <text
                key={`ht-${hIdx}`}
                x={left + (hIdx + 0.5) * cellW}
                y={top + nLayers * cellH + 16}
                textAnchor="middle"
                fill={hoverHead === hIdx ? 'var(--ink)' : 'var(--muted)'}
                style={{ font: '500 10px var(--mono)' }}
              >
                h{hIdx}
              </text>
            );
          })}
        </svg>
      </div>

      {/* Exact per-layer solo predictions + weight strip */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: `repeat(${nLayers}, minmax(0, 1fr))`,
          gap: '0.35rem',
          marginTop: '0.6rem',
          fontFamily: 'var(--mono)',
          fontSize: '0.75rem',
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        {ex.layer_indices.map((lNum, lIdx) => {
          const pred = ex.per_layer_preds[lIdx];
          const right = pred === ex.target_token;
          return (
            <div
              key={`pill-${lNum}`}
              style={{
                padding: '0.32rem 0.4rem',
                borderRadius: 6,
                background: 'var(--surface)',
                border: `1px solid ${right ? 'var(--c3)' : 'var(--grid)'}`,
                textAlign: 'center',
              }}
            >
              <div style={{ color: 'var(--muted)', fontSize: '0.7rem' }}>L{lNum}</div>
              <div style={{ color: right ? 'var(--c3)' : 'var(--ink)', fontWeight: 600 }}>
                {fmtTok(pred)}
              </div>
              <div style={{ color: 'var(--c1)', fontSize: '0.72rem' }}>
                {(activeRow[lIdx] * 100).toFixed(1)}%
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
