import { useEffect, useState } from 'react';
import * as d3 from 'd3';

// Multi-model Phase A n_heads channel-slicing ablation figure (N = 8, base..h=128).
// Overlays all 4 frozen models on normalized Δ% ppl and Δ Top-1 (pp) axes with
// a compact color-coded hover readout box below the chart.

interface NHeadsPoint {
  label: string;
  n_heads: number;
  d_head: number;
  d_qk?: number;
  val_nll: number;
  ppl: number;
  top1: number;
  top5: number;
  net: number;
  n_params?: number;
}

interface ModelSweep {
  id: string;
  name: string;
  model: string;
  d_model: number;
  qk_dim: number;
  fitted_temp: number;
  params_label: string;
  regime: string;
  points: NHeadsPoint[];
}

interface LayerAttnData {
  phase_a_n_heads_by_model?: ModelSweep[];
}

const MODEL_STYLE: Record<string, { color: string; dashed?: boolean }> = {
  gemma_1b: { color: 'var(--c1)' },
  gemma_4b: { color: 'var(--c4)' },
  qwen3_8b: { color: 'var(--c3)' },
  olmo_7b: { color: 'var(--muted)', dashed: true },
};

const LABELS = ['base', '1', '4', '8', '16', '32', '64', '128'];
const LABEL_SET = new Set(LABELS);

function pctPplDelta(valNll: number, baseNll: number): number {
  return (Math.exp(valNll - baseNll) - 1) * 100;
}

function fmtSigned(val: number, decimals: number, suffix = ''): string {
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(decimals)}${suffix}`;
}

export default function NHeadsAblation() {
  const [sweeps, setSweeps] = useState<ModelSweep[] | null>(null);
  const [hoverLabel, setHoverLabel] = useState<string>('64');

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => {
        if (d.phase_a_n_heads_by_model && d.phase_a_n_heads_by_model.length > 0) {
          const filtered = d.phase_a_n_heads_by_model.map((s) => ({
            ...s,
            points: s.points.filter((p) => LABEL_SET.has(p.label)),
          }));
          setSweeps(filtered);
        }
      })
      .catch(() => {});
  }, []);

  if (!sweeps) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading n_heads ablation...
      </div>
    );
  }

  const W = 720;
  const H = 342;
  const margin = { top: 20, right: 24, bottom: 42, left: 60 };
  const innerW = W - margin.left - margin.right;
  const topH = 128;
  const gap = 30;
  const botY = topH + gap;
  const botH = 120;

  const xScale = d3.scalePoint().domain(LABELS).range([14, innerW - 14]);
  const yPpl = d3.scaleLinear().domain([-9.0, 1.2]).range([topH, 0]);
  const yTop1 = d3.scaleLinear().domain([-0.25, 1.0]).range([botH, 0]);

  const activeLbl = LABEL_SET.has(hoverLabel) ? hoverLabel : '64';
  const colStep = (innerW - 28) / (LABELS.length - 1);

  return (
    <div>
      <div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
          <g transform={`translate(${margin.left},${margin.top})`}>
            <line
              x1={xScale(activeLbl)}
              x2={xScale(activeLbl)}
              y1={0}
              y2={botY + botH}
              stroke="var(--ink)"
              strokeOpacity={0.22}
              strokeDasharray="3 3"
            />

            {/* Top panel: % Perplexity change vs calibrated base */}
            {[-8, -6, -4, -2, 0].map((t) => (
              <g key={`ppl-${t}`} transform={`translate(0,${yPpl(t)})`}>
                <line
                  x1={0}
                  x2={innerW}
                  stroke={t === 0 ? 'var(--muted)' : 'var(--grid)'}
                  strokeOpacity={t === 0 ? 0.45 : 0.6}
                  strokeDasharray={t === 0 ? '4 4' : undefined}
                />
                <text
                  x={-8}
                  dy="0.32em"
                  textAnchor="end"
                  fill="var(--muted)"
                  style={{ font: '400 10.5px var(--mono)' }}
                >
                  {t === 0 ? '0%' : `${t}%`}
                </text>
              </g>
            ))}
            <text x={0} y={-6} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
              Perplexity change vs. calibrated baseline (Δ% ppl · lower is better)
            </text>

            {sweeps.map((s) => {
              const st = MODEL_STYLE[s.id] ?? { color: 'var(--c1)' };
              const baseNll = s.points[0].val_nll;
              const lineGen = d3
                .line<NHeadsPoint>()
                .x((p) => xScale(p.label)!)
                .y((p) => yPpl(pctPplDelta(p.val_nll, baseNll)))
                .curve(d3.curveMonotoneX);

              return (
                <g key={`ppl-series-${s.id}`}>
                  <path
                    d={lineGen(s.points) ?? ''}
                    fill="none"
                    stroke={st.color}
                    strokeWidth={st.dashed ? 1.35 : 1.6}
                    strokeDasharray={st.dashed ? '4.5 3' : undefined}
                  />
                  {s.points.map((pt) => {
                    const isHot = pt.label === activeLbl;
                    return (
                      <circle
                        key={`p-${s.id}-${pt.label}`}
                        cx={xScale(pt.label)}
                        cy={yPpl(pctPplDelta(pt.val_nll, baseNll))}
                        r={isHot ? 4 : 2.4}
                        fill={isHot ? st.color : 'var(--bg)'}
                        stroke={st.color}
                        strokeWidth={1.5}
                      />
                    );
                  })}
                </g>
              );
            })}

            {/* Bottom panel: Δ Top-1 accuracy (percentage points) */}
            <g transform={`translate(0,${botY})`}>
              {[0, 0.25, 0.5, 0.75, 1.0].map((t) => (
                <g key={`t1-${t}`} transform={`translate(0,${yTop1(t)})`}>
                  <line
                    x1={0}
                    x2={innerW}
                    stroke={t === 0 ? 'var(--muted)' : 'var(--grid)'}
                    strokeOpacity={t === 0 ? 0.45 : 0.6}
                    strokeDasharray={t === 0 ? '4 4' : undefined}
                  />
                  <text
                    x={-8}
                    dy="0.32em"
                    textAnchor="end"
                    fill="var(--muted)"
                    style={{ font: '400 10.5px var(--mono)' }}
                  >
                    {t === 0 ? '0.0' : `+${t.toFixed(2)}`}
                  </text>
                </g>
              ))}
              <text x={0} y={-6} fill="var(--ink)" style={{ font: '600 11px var(--sans)' }}>
                Top-1 accuracy change vs. baseline (Δ percentage points · higher is better)
              </text>

              {sweeps.map((s) => {
                const st = MODEL_STYLE[s.id] ?? { color: 'var(--c1)' };
                const baseTop1 = s.points[0].top1;
                const lineGen = d3
                  .line<NHeadsPoint>()
                  .x((p) => xScale(p.label)!)
                  .y((p) => yTop1((p.top1 - baseTop1) * 100))
                  .curve(d3.curveMonotoneX);

                return (
                  <g key={`t1-series-${s.id}`}>
                    <path
                      d={lineGen(s.points) ?? ''}
                      fill="none"
                      stroke={st.color}
                      strokeWidth={st.dashed ? 1.35 : 1.6}
                      strokeDasharray={st.dashed ? '4.5 3' : undefined}
                    />
                    {s.points.map((pt) => {
                      const isHot = pt.label === activeLbl;
                      return (
                        <circle
                          key={`t-${s.id}-${pt.label}`}
                          cx={xScale(pt.label)}
                          cy={yTop1((pt.top1 - baseTop1) * 100)}
                          r={isHot ? 4 : 2.4}
                          fill={isHot ? st.color : 'var(--bg)'}
                          stroke={st.color}
                          strokeWidth={1.5}
                        />
                      );
                    })}
                  </g>
                );
              })}

              {LABELS.map((lbl) => (
                <text
                  key={`xl-${lbl}`}
                  x={xScale(lbl)}
                  y={botH + 20}
                  textAnchor="middle"
                  fill={lbl === activeLbl ? 'var(--ink)' : 'var(--muted)'}
                  style={{
                    font: `${lbl === activeLbl ? 700 : 500} 11px var(--mono)`,
                    cursor: 'pointer',
                  }}
                  onMouseEnter={() => setHoverLabel(lbl)}
                >
                  {lbl === 'base' ? 'base' : `h=${lbl}`}
                </text>
              ))}
              <text
                x={innerW / 2}
                y={botH + 38}
                textAnchor="middle"
                fill="var(--muted)"
                style={{ font: '500 11px var(--sans)' }}
              >
                Number of channel-slice heads (frozen backbones, N = 8, constant Q/K param budget per model)
              </text>
            </g>

            {/* Full-column hover targets */}
            {LABELS.map((lbl) => (
              <rect
                key={`hs-${lbl}`}
                x={xScale(lbl)! - colStep / 2}
                y={0}
                width={colStep}
                height={botY + botH + 24}
                fill="transparent"
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverLabel(lbl)}
              />
            ))}
          </g>
        </svg>
      </div>

      {/* Compact color-coded readout box below graph */}
      <div
        style={{
          marginTop: '0.5rem',
          padding: '0.45rem 0.65rem',
          borderRadius: 8,
          background: 'var(--surface)',
          border: '1px solid var(--grid)',
          fontSize: '0.7rem',
          lineHeight: 1.45,
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        <div style={{ color: 'var(--ink)', fontWeight: 650, marginBottom: '0.25rem' }}>
          {activeLbl === 'base' ? 'Calibrated baseline (last_layer, N = 1)' : `n_heads = ${activeLbl}`}
        </div>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
            gap: '0.2rem 1.25rem',
          }}
        >
          {sweeps.map((s) => {
            const st = MODEL_STYLE[s.id] ?? { color: 'var(--c1)' };
            const base = s.points[0];
            const pt = s.points.find((p) => p.label === activeLbl) ?? base;
            const dPpl = pctPplDelta(pt.val_nll, base.val_nll);
            const dT1 = (pt.top1 - base.top1) * 100;

            return (
              <div
                key={`ro-${s.id}`}
                style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', minWidth: 0 }}
              >
                <svg width={12} height={8} style={{ flexShrink: 0 }}>
                  <line
                    x1={0}
                    x2={12}
                    y1={4}
                    y2={4}
                    stroke={st.color}
                    strokeWidth={1.6}
                    strokeDasharray={st.dashed ? '3 2' : undefined}
                  />
                </svg>
                <span style={{ color: st.color, fontWeight: 650 }}>{s.name}</span>
                <span style={{ color: 'var(--muted)' }}>·</span>
                <strong style={{ color: 'var(--ink)' }}>{fmtSigned(dPpl, 1, '%')}</strong>
                <span style={{ color: 'var(--muted)' }}>ppl,</span>
                <strong style={{ color: 'var(--ink)' }}>{fmtSigned(dT1, 2, 'pp')}</strong>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
