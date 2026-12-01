import { useEffect, useState } from 'react';
import * as d3 from 'd3';

// Standalone 4-way Phase B summary figure (12L / 512d, 30.02M tokens, seed = 42):
// Standard Transformer, Last-N Readout (ours), Block AttnRes (Kimi, Fig. 2),
// and DeepCrossAttention (Google, GRN-v3 + Fig. 4).

interface HistoryPoint {
  step: number;
  tokens_seen: number;
  cum_flops: number;
  train_wall_sec: number;
  val_nll: number;
  val_ppl: number;
  val_top1: number;
}

interface ArchData {
  params: number;
  flops_per_token: number;
  history: HistoryPoint[];
}

interface LayerAttnData {
  phase_b_12l: Record<string, ArchData>;
}

const ROW_META = [
  { key: 'standard', name: 'Standard', color: 'var(--muted)' },
  { key: 'last_n_readout', name: 'Last-N readout (ours)', color: 'var(--c1)' },
  { key: 'block_attnres', name: 'Block AttnRes (Kimi)', color: 'var(--c2)' },
  { key: 'dca', name: 'DCA (Google)', color: 'var(--c3)' },
] as const;

export default function PhaseBComparison() {
  const [pb, setPb] = useState<Record<string, ArchData> | null>(null);
  const [hoverKey, setHoverKey] = useState<string>('last_n_readout');

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => setPb(d.phase_b_12l))
      .catch(() => {});
  }, []);

  if (!pb) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading Phase B comparison...
      </div>
    );
  }

  const baseLast = pb.standard.history[pb.standard.history.length - 1];
  const rows = ROW_META.map((m) => {
    const arch = pb[m.key];
    const last = arch.history[arch.history.length - 1];
    const pplPct = (Math.exp(last.val_nll - baseLast.val_nll) - 1) * 100;
    const wallMin = last.train_wall_sec / 60;
    const tokPerSec = last.tokens_seen / last.train_wall_sec;
    const flopsPf = last.cum_flops / 1e15;
    const sub = `${(arch.params / 1e6).toFixed(1)}M · ${flopsPf.toFixed(2)} PF`;
    return {
      ...m,
      sub,
      params: arch.params,
      flopsPf,
      valNll: last.val_nll,
      deltaNll: last.val_nll - baseLast.val_nll,
      valPpl: last.val_ppl,
      pplPct,
      valTop1: last.val_top1,
      wallMin,
      wallPct: ((last.train_wall_sec / baseLast.train_wall_sec) - 1) * 100,
      tokPerSec,
    };
  });

  const W = 740;
  const H = 232;
  const labelW = 160;
  const colGap = 24;
  const rightPad = 8;
  const colW = (W - labelW - colGap * 2 - rightPad) / 3;
  const barW = colW - 48;

  const x1 = labelW;
  const x2 = x1 + colW + colGap;
  const x3 = x2 + colW + colGap;

  const pplScale = d3.scaleLinear().domain([0, 23]).range([0, barW]);
  const top1Scale = d3.scaleLinear().domain([45.5, 51.0]).range([0, barW]);
  const wallScale = d3.scaleLinear().domain([0, 60]).range([0, barW]);

  const baseTop1X = x2 + top1Scale(baseLast.val_top1 * 100);
  const baseWallX = x3 + wallScale(baseLast.train_wall_sec / 60);

  const rowTop = 36;
  const rowStep = 46;
  const gridBottom = rowTop + rows.length * rowStep - 10;

  const active = rows.find((r) => r.key === hoverKey) ?? rows[1];

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
        {/* Column headers */}
        <text x={x1} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          Val Δ% ppl (more is better)
        </text>
        <text x={x2} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          Val Top-1 accuracy
        </text>
        <text x={x3} y={18} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
          Eager wall time (lower is faster)
        </text>

        {/* Baseline reference lines */}
        {[baseTop1X, baseWallX].map((bx, idx) => (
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
          const bw2 = Math.max(2, top1Scale(r.valTop1 * 100));
          const bw3 = Math.max(2, wallScale(r.wallMin));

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

              {/* Col 1: Val Δ% ppl */}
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

              {/* Col 2: Val Top-1 */}
              <rect x={x2} y={5} width={barW} height={21} rx={4} fill="var(--surface)" />
              <rect x={x2} y={5} width={bw2} height={21} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x2 + barW + 6}
                y={19.5}
                fill={r.color}
                style={{ font: '650 10px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {(r.valTop1 * 100).toFixed(2)}%
              </text>

              {/* Col 3: Wall time */}
              <rect x={x3} y={5} width={barW} height={21} rx={4} fill="var(--surface)" />
              <rect x={x3} y={5} width={bw3} height={21} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x3 + barW + 6}
                y={19.5}
                fill={r.color}
                style={{ font: '650 10px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {r.wallMin.toFixed(1)}m
              </text>
            </g>
          );
        })}
      </svg>

      {/* Compact single-line detail bar below graph */}
      <div
        style={{
          marginTop: '0.4rem',
          padding: '0.35rem 0.6rem',
          borderRadius: 8,
          background: 'var(--surface)',
          border: '1px solid var(--grid)',
          fontSize: '0.66rem',
          lineHeight: 1.35,
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          gap: '0.2rem 0.75rem',
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        <span style={{ color: active.color, fontWeight: 650 }}>{active.name}</span>
        <span>
          <span style={{ color: 'var(--muted)' }}>NLL </span>
          <strong style={{ color: 'var(--ink)' }}>{active.valNll.toFixed(4)}</strong>
          <span style={{ color: 'var(--muted)' }}>
            {' '}
            ({active.deltaNll === 0 ? '0.000' : active.deltaNll.toFixed(3)})
          </span>
        </span>
        <span>
          <span style={{ color: 'var(--muted)' }}>PPL </span>
          <strong style={{ color: 'var(--ink)' }}>{active.valPpl.toFixed(2)}</strong>
        </span>
        <span>
          <span style={{ color: 'var(--muted)' }}>Top-1 </span>
          <strong style={{ color: 'var(--ink)' }}>{(active.valTop1 * 100).toFixed(2)}%</strong>
        </span>
        <span>
          <strong style={{ color: 'var(--ink)' }}>{(active.tokPerSec / 1000).toFixed(1)}k tok/s</strong>
          <span style={{ color: 'var(--muted)' }}>
            {' '}
            ({active.wallPct <= 0.1 ? '1.0×' : `+${active.wallPct.toFixed(0)}%`})
          </span>
        </span>
      </div>
    </div>
  );
}
