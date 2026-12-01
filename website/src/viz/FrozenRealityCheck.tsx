import { useEffect, useState } from 'react';
import * as d3 from 'd3';

// Two-tab interactive figure for the Phase A frozen-backbone reality check:
//   Tab 1: 5-way Qwen3-8B comparison (~4.2M matched params): Base, Route N=8,
//          Route N=8 + Orth. Rot, N=1 Residual MLP, and Real Multi-Layer LoRA
//          across Dolmino NLL, MMLU (300), and ARC-Challenge (300).
//   Tab 2: Cross-family generalization (Gemma-1B, Gemma-4B, Qwen3-8B, OLMo-3-7B).

type CheckTab = 'adapter' | 'cross_family';

interface CrossFamilyRow {
  model: string;
  in_dist: boolean;
  tau: number;
  base_nll: number;
  route_nll: number;
  ppl_pct: number;
  base_top1: number;
  route_top1: number;
}

interface QwenRow {
  n_params: number;
  dolmino_nll: number;
  delta_nll: number;
  dolmino_top1: number;
  mmlu_acc: number;
  arc_acc: number;
}

interface LayerAttnData {
  cross_family: CrossFamilyRow[];
  qwen8b_complete: Record<string, QwenRow>;
}

export default function FrozenRealityCheck() {
  const [data, setData] = useState<LayerAttnData | null>(null);
  const [tab, setTab] = useState<CheckTab>('adapter');

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => setData(d))
      .catch(() => {});
  }, []);

  if (!data) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading Phase A evaluation data...
      </div>
    );
  }

  return (
    <div>
      <div className="viz-controls">
        <div className="segmented" role="group" aria-label="Phase A comparison">
          <button
            type="button"
            aria-pressed={tab === 'adapter'}
            onClick={() => setTab('adapter')}
          >
            Qwen3-8B: Route vs. LoRA & N=1 MLP
          </button>
          <button
            type="button"
            aria-pressed={tab === 'cross_family'}
            onClick={() => setTab('cross_family')}
          >
            Cross-family (OOD vs. in-dist)
          </button>
        </div>
      </div>

      {tab === 'adapter' ? (
        <AdapterPanel q={data.qwen8b_complete} />
      ) : (
        <CrossFamilyPanel rows={data.cross_family} />
      )}
    </div>
  );
}

function AdapterPanel({ q }: { q: Record<string, QwenRow> }) {
  const rows = [
    { key: 'base', name: 'Base (last layer)', sub: '1 param (temp)', color: 'var(--muted)' },
    { key: 'route_n8', name: 'Route N=8 (ours)', sub: '4.21M (d_qk=16)', color: 'var(--c1)' },
    { key: 'route_n8_rot', name: 'Route N=8 + orth. R', sub: '4.34M (K=32 refl.)', color: 'var(--c4)' },
    { key: 'adapter_n1', name: 'N=1 MLP adapter', sub: '4.20M (h_L only)', color: 'var(--c2)' },
    { key: 'lora', name: 'LoRA (L28..35 q/o)', sub: '4.19M (rank=32)', color: 'var(--c3)' },
  ].map((meta) => ({ ...meta, ...q[meta.key] }));

  const W = 740;
  const H = 310;
  const labelW = 152;
  const colGap = 24;
  const colW = (W - labelW - colGap * 2 - 20) / 3;

  const nllScale = d3.scaleLinear().domain([0, 0.11]).range([0, colW - 56]);
  const mmluScale = d3.scaleLinear().domain([66, 72]).range([0, colW - 48]);
  const arcScale = d3.scaleLinear().domain([88, 93]).range([0, colW - 48]);

  const x1 = labelW;
  const x2 = x1 + colW + colGap;
  const x3 = x2 + colW + colGap;

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
        <text x={x1} y={20} fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
          Dolmino Val Δ NLL
        </text>
        <text x={x2} y={20} fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
          MMLU (300 Qs)
        </text>
        <text x={x3} y={20} fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
          ARC-Challenge (300)
        </text>

        {rows.map((r, i) => {
          const y = 40 + i * 48;
          const bw1 = Math.max(2, nllScale(Math.abs(r.delta_nll)));
          const bw2 = Math.max(2, mmluScale(r.mmlu_acc * 100));
          const bw3 = Math.max(2, arcScale(r.arc_acc * 100));

          return (
            <g key={r.key} transform={`translate(0,${y})`}>
              <text
                x={labelW - 12}
                y={13}
                textAnchor="end"
                fill="var(--ink)"
                style={{ font: '600 11.5px var(--sans)' }}
              >
                {r.name}
              </text>
              <text
                x={labelW - 12}
                y={28}
                textAnchor="end"
                fill="var(--muted)"
                style={{ font: '400 10px var(--mono)' }}
              >
                {r.sub}
              </text>

              {/* Col 1: Dolmino delta NLL */}
              <rect x={x1} y={5} width={colW - 56} height={22} rx={4} fill="var(--surface)" />
              <rect x={x1} y={5} width={bw1} height={22} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x1 + bw1 + 6}
                y={20}
                fill={r.color}
                style={{ font: '650 10.5px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {r.delta_nll === 0 ? '0.000' : r.delta_nll.toFixed(4)}
              </text>

              {/* Col 2: MMLU */}
              <rect x={x2} y={5} width={colW - 48} height={22} rx={4} fill="var(--surface)" />
              <rect x={x2} y={5} width={bw2} height={22} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x2 + bw2 + 6}
                y={20}
                fill={r.color}
                style={{ font: '650 10.5px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {(r.mmlu_acc * 100).toFixed(1)}%
              </text>

              {/* Col 3: ARC-Challenge */}
              <rect x={x3} y={5} width={colW - 48} height={22} rx={4} fill="var(--surface)" />
              <rect x={x3} y={5} width={bw3} height={22} rx={4} fill={r.color} fillOpacity={0.85} />
              <text
                x={x3 + bw3 + 6}
                y={20}
                fill={r.color}
                style={{ font: '650 10.5px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
              >
                {(r.arc_acc * 100).toFixed(1)}%
              </text>
            </g>
          );
        })}

        <text x={x1} y={H - 8} fill="var(--muted)" style={{ font: '400 10.5px var(--sans)' }}>
          Matched ~4.2M params on frozen Qwen3-8B: real LoRA and N=1 MLP beat pure routing ~2.5x on NLL and +1% on MMLU.
        </text>
      </svg>
    </div>
  );
}

function CrossFamilyPanel({ rows }: { rows: CrossFamilyRow[] }) {
  const W = 720;
  const H = 248;
  const margin = { top: 28, right: 135, bottom: 32, left: 120 };
  const innerW = W - margin.left - margin.right;

  const xScale = d3.scaleLinear().domain([-11.5, 3]).range([0, innerW]);
  const zeroX = xScale(0);

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
        <g transform={`translate(${margin.left},${margin.top})`}>
          <line
            x1={zeroX}
            x2={zeroX}
            y1={-6}
            y2={rows.length * 46}
            stroke="var(--ink)"
            strokeOpacity={0.5}
          />
          <text
            x={zeroX}
            y={-12}
            textAnchor="middle"
            fill="var(--muted)"
            style={{ font: '500 11px var(--mono)' }}
          >
            0% (calibrated baseline)
          </text>

          {rows.map((r, i) => {
            const y = i * 46 + 8;
            const isGain = r.ppl_pct < 0;
            const x0 = isGain ? xScale(r.ppl_pct) : zeroX;
            const bw = Math.abs(xScale(r.ppl_pct) - zeroX);
            const barColor = r.in_dist ? 'var(--c4)' : 'var(--c3)';
            const dTop1 = ((r.route_top1 - r.base_top1) * 100).toFixed(2);

            return (
              <g key={r.model} transform={`translate(0,${y})`}>
                <text
                  x={-12}
                  y={16}
                  textAnchor="end"
                  fill="var(--ink)"
                  style={{ font: '600 12px var(--sans)' }}
                >
                  {r.model}
                </text>
                <text
                  x={-12}
                  y={30}
                  textAnchor="end"
                  fill="var(--muted)"
                  style={{ font: '400 10px var(--mono)' }}
                >
                  tau*={r.tau.toFixed(2)} {r.in_dist ? '(in-dist)' : '(OOD)'}
                </text>

                <rect
                  x={x0}
                  y={4}
                  width={Math.max(4, bw)}
                  height={26}
                  rx={5}
                  fill={barColor}
                  fillOpacity={0.85}
                />

                <text
                  x={isGain ? x0 - 8 : x0 + bw + 8}
                  y={21}
                  textAnchor={isGain ? 'end' : 'start'}
                  fill={barColor}
                  style={{ font: '650 11.5px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
                >
                  {r.ppl_pct > 0 ? `+${r.ppl_pct.toFixed(1)}%` : `${r.ppl_pct.toFixed(1)}%`} ppl
                </text>

                <text
                  x={innerW + 12}
                  y={21}
                  fill="var(--muted)"
                  style={{ font: '500 11px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
                >
                  top1 {Number(dTop1) >= 0 ? `+${dTop1}%` : `${dTop1}%`}
                </text>
              </g>
            );
          })}

          <text
            x={innerW / 2}
            y={rows.length * 46 + 18}
            textAnchor="middle"
            fill="var(--muted)"
            style={{ font: '400 11px var(--sans)' }}
          >
            Perplexity change on Dolmino (N = 8, n_heads = 32); OLMo-3 was mid-trained on Dolmino
          </text>
        </g>
      </svg>
    </div>
  );
}
