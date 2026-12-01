import { useEffect, useState } from 'react';
import * as d3 from 'd3';

// Standalone 4-way Phase A comparison on frozen Qwen3-8B (~4.2M matched params):
// Base (last layer, calibrated), Route N=8 (h=32), N=1 Residual MLP, and LoRA (L28-35 q/o).
// Displays Dolmino Δ% ppl, Dolmino Top-1, zero-shot MMLU (300), and ARC-Challenge (300).

interface QwenRow {
  n_params: number;
  dolmino_nll: number;
  delta_nll: number;
  dolmino_top1: number;
  mmlu_acc: number;
  arc_acc: number;
}

interface LayerAttnData {
  qwen8b_complete: Record<string, QwenRow>;
}

const ROW_META = [
  { key: 'base', name: 'Base (last layer)', sub: '1 param (τ*)', color: 'var(--muted)' },
  { key: 'route_n8', name: 'Route N=8 (h=32)', sub: '4.21M (d_qk=16)', color: 'var(--c1)' },
  { key: 'adapter_n1', name: 'N=1 MLP adapter', sub: '4.20M (h_L only)', color: 'var(--c2)' },
  { key: 'lora', name: 'LoRA (L28–35 q/o)', sub: '4.19M (rank=32)', color: 'var(--c3)' },
] as const;

export default function PhaseAComparison() {
  const [q, setQ] = useState<Record<string, QwenRow> | null>(null);
  const [hoverKey, setHoverKey] = useState<string>('route_n8');

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => setQ(d.qwen8b_complete))
      .catch(() => {});
  }, []);

  if (!q) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading Phase A comparison...
      </div>
    );
  }

  const base = q.base;
  const rows = ROW_META.map((m) => {
    const r = q[m.key];
    const pplPct = (Math.exp(r.dolmino_nll - base.dolmino_nll) - 1) * 100;
    return { ...m, ...r, pplPct };
  });

  const W = 740;
  const H = 232;
  const labelW = 148;
  const colGap = 18;
  const rightPad = 8;
  const colW = (W - labelW - colGap * 3 - rightPad) / 4;
  const barW = colW - 44;

  const x1 = labelW;
  const x2 = x1 + colW + colGap;
  const x3 = x2 + colW + colGap;
  const x4 = x3 + colW + colGap;

  const pplScale = d3.scaleLinear().domain([0, 10]).range([0, barW]);
  const top1Scale = d3.scaleLinear().domain([60.5, 63.0]).range([0, barW]);
  const mmluScale = d3.scaleLinear().domain([67.5, 71.0]).range([0, barW]);
  const arcScale = d3.scaleLinear().domain([89.5, 92.5]).range([0, barW]);

  const baseTop1X = x2 + top1Scale(base.dolmino_top1 * 100);
  const baseMmluX = x3 + mmluScale(base.mmlu_acc * 100);
  const baseArcX = x4 + arcScale(base.arc_acc * 100);

  const rowTop = 36;
  const rowStep = 46;
  const gridBottom = rowTop + rows.length * rowStep - 10;

  const active = rows.find((r) => r.key === hoverKey) ?? rows[1];

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
        {/* Column headers */}
        <text x={x1} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          Dolmino Δ% ppl
        </text>
        <text x={x2} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          Dolmino Top-1
        </text>
        <text x={x3} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          MMLU (300)
        </text>
        <text x={x4} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          ARC-Challenge (300)
        </text>

        {/* Subtle baseline reference lines */}
        {[baseTop1X, baseMmluX, baseArcX].map((bx, idx) => (
          <line
            key={`ref-${idx}`}
            x1={bx}
            x2={bx}
            y1={rowTop - 4}
            y2={gridBottom}
            stroke="var(--muted)"
            strokeOpacity={0.35}
            strokeDasharray="3 3"
          />
        ))}

        {rows.map((r, i) => {
          const y = rowTop + i * rowStep;
          const isHot = r.key === active.key;
          const bw1 = Math.max(2, pplScale(Math.max(0, -r.pplPct)));
          const bw2 = Math.max(2, top1Scale(r.dolmino_top1 * 100));
          const bw3 = Math.max(2, mmluScale(r.mmlu_acc * 100));
          const bw4 = Math.max(2, arcScale(r.arc_acc * 100));

          return (
            <g
              key={r.key}
              transform={`translate(0,${y})`}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => setHoverKey(r.key)}
            >
              {isHot && (
                <rect
                  x={2}
                  y={-3}
                  width={W - 4}
                  height={38}
                  rx={6}
                  fill="var(--surface)"
                  fillOpacity={0.55}
                />
              )}

              <text
                x={labelW - 12}
                y={13}
                textAnchor="end"
                fill="var(--ink)"
                style={{ font: `${isHot ? 700 : 600} 11px var(--sans)` }}
              >
                {r.name}
              </text>
              <text
                x={labelW - 12}
                y={27}
                textAnchor="end"
                fill="var(--muted)"
                style={{ font: '400 9.5px var(--mono)' }}
              >
                {r.sub}
              </text>

              {/* Col 1: Dolmino Δ% ppl */}
              <rect x={x1} y={5} width={barW} height={21} rx={4} fill="var(--surface)" />
              <rect x={x1} y={5} width={bw1} height={21} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x1 + barW + 6}
                y={19.5}
                fill={r.color}
                style={{ font: '650 10px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {r.pplPct === 0 ? '0.0%' : `${r.pplPct.toFixed(1)}%`}
              </text>

              {/* Col 2: Dolmino Top-1 */}
              <rect x={x2} y={5} width={barW} height={21} rx={4} fill="var(--surface)" />
              <rect x={x2} y={5} width={bw2} height={21} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x2 + barW + 6}
                y={19.5}
                fill={r.color}
                style={{ font: '650 10px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {(r.dolmino_top1 * 100).toFixed(1)}%
              </text>

              {/* Col 3: MMLU */}
              <rect x={x3} y={5} width={barW} height={21} rx={4} fill="var(--surface)" />
              <rect x={x3} y={5} width={bw3} height={21} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x3 + barW + 6}
                y={19.5}
                fill={r.color}
                style={{ font: '650 10px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {(r.mmlu_acc * 100).toFixed(1)}%
              </text>

              {/* Col 4: ARC-Challenge */}
              <rect x={x4} y={5} width={barW} height={21} rx={4} fill="var(--surface)" />
              <rect x={x4} y={5} width={bw4} height={21} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x4 + barW + 6}
                y={19.5}
                fill={r.color}
                style={{ font: '650 10px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {(r.arc_acc * 100).toFixed(1)}%
              </text>
            </g>
          );
        })}
      </svg>

      {/* Compact single-line detail bar below graph */}
      <div
        style={{
          marginTop: '0.4rem',
          padding: '0.4rem 0.65rem',
          borderRadius: 8,
          background: 'var(--surface)',
          border: '1px solid var(--grid)',
          fontSize: '0.7rem',
          lineHeight: 1.4,
          display: 'flex',
          flexWrap: 'wrap',
          gap: '0.25rem 1.1rem',
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        <span style={{ color: active.color, fontWeight: 650 }}>{active.name}</span>
        <span>
          <span style={{ color: 'var(--muted)' }}>Val NLL: </span>
          <strong style={{ color: 'var(--ink)' }}>{active.dolmino_nll.toFixed(4)}</strong>
          <span style={{ color: 'var(--muted)' }}>
            {' '}
            ({active.delta_nll === 0 ? '0.0000' : active.delta_nll.toFixed(4)})
          </span>
        </span>
        <span>
          <span style={{ color: 'var(--muted)' }}>Top-1: </span>
          <strong style={{ color: 'var(--ink)' }}>{(active.dolmino_top1 * 100).toFixed(2)}%</strong>
        </span>
        <span>
          <span style={{ color: 'var(--muted)' }}>MMLU: </span>
          <strong style={{ color: 'var(--ink)' }}>{(active.mmlu_acc * 100).toFixed(2)}%</strong>
        </span>
        <span>
          <span style={{ color: 'var(--muted)' }}>ARC-C: </span>
          <strong style={{ color: 'var(--ink)' }}>{(active.arc_acc * 100).toFixed(2)}%</strong>
        </span>
      </div>
    </div>
  );
}
