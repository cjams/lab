import { useEffect, useState } from 'react';
import * as d3 from 'd3';
import NHeadsAblation from './NHeadsAblation';

// Two-tab interactive figure:
//   Tab 1: Layer Co-Adaptation (Phase B 12L post-train logit lens across layers 8..11)
//   Tab 2: Multi-Head Channel Slicing (Phase A n_heads ablation across all 4 frozen models)

type PanelTab = 'coadapt' | 'heads';

interface LayerAttnData {
  phase_b_12l: {
    standard: {
      history: { val_nll: number }[];
      logit_lens: { per_layer_nll: Record<string, number>; per_layer_top1: Record<string, number> };
    };
    last_n_readout: {
      history: { val_nll: number }[];
      logit_lens: { per_layer_nll: Record<string, number>; per_layer_top1: Record<string, number> };
    };
  };
}

export default function CoAdaptationAndHeads() {
  const [data, setData] = useState<LayerAttnData | null>(null);
  const [tab, setTab] = useState<PanelTab>('coadapt');

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => setData(d))
      .catch(() => {});
  }, []);

  if (!data) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading diagnostic data...
      </div>
    );
  }

  return (
    <div>
      <div className="viz-controls">
        <div className="segmented" role="group" aria-label="Diagnostic view">
          <button
            type="button"
            aria-pressed={tab === 'coadapt'}
            onClick={() => setTab('coadapt')}
          >
            Phase B: Layer co-adaptation
          </button>
          <button
            type="button"
            aria-pressed={tab === 'heads'}
            onClick={() => setTab('heads')}
          >
            Phase A: Multi-head slicing (n_heads)
          </button>
        </div>
      </div>

      {tab === 'coadapt' ? <CoAdaptPanel data={data} /> : <NHeadsAblation />}
    </div>
  );
}

function CoAdaptPanel({ data }: { data: LayerAttnData }) {
  const layers = ['8', '9', '10', '11'];
  const stdLens = data.phase_b_12l.standard.logit_lens.per_layer_nll;
  const lnrLens = data.phase_b_12l.last_n_readout.logit_lens.per_layer_nll;
  const stdOut = data.phase_b_12l.standard.history.at(-1)!.val_nll;
  const lnrOut = data.phase_b_12l.last_n_readout.history.at(-1)!.val_nll;

  const W = 720;
  const H = 310;
  const margin = { top: 24, right: 165, bottom: 44, left: 56 };
  const innerW = W - margin.left - margin.right;
  const innerH = H - margin.top - margin.bottom;

  const xScale = d3.scalePoint().domain(layers).range([24, innerW - 24]);
  const yScale = d3.scaleLinear().domain([2.68, 3.75]).range([innerH, 0]);
  const yTicks = [2.75, 3.0, 3.25, 3.5, 3.75];

  const stdPts = layers.map((l) => ({ l, y: stdLens[l] }));
  const lnrPts = layers.map((l) => ({ l, y: lnrLens[l] }));

  const line = d3
    .line<{ l: string; y: number }>()
    .x((d) => xScale(d.l)!)
    .y((d) => yScale(d.y));

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
        <g transform={`translate(${margin.left},${margin.top})`}>
          {yTicks.map((t) => (
            <g key={t} transform={`translate(0,${yScale(t)})`}>
              <line x1={0} x2={innerW} stroke="var(--grid)" strokeOpacity={0.65} />
              <text
                x={-10}
                dy="0.32em"
                textAnchor="end"
                fill="var(--muted)"
                style={{ font: '400 11px var(--mono)' }}
              >
                {t.toFixed(2)}
              </text>
            </g>
          ))}

          {/* X axis labels */}
          {layers.map((l) => (
            <text
              key={l}
              x={xScale(l)}
              y={innerH + 22}
              textAnchor="middle"
              fill={l === '11' ? 'var(--ink)' : 'var(--muted)'}
              style={{ font: `${l === '11' ? 650 : 500} 12px var(--mono)` }}
            >
              Layer {l}
            </text>
          ))}
          <text
            x={innerW / 2}
            y={innerH + 40}
            textAnchor="middle"
            fill="var(--muted)"
            style={{ font: '500 11.5px var(--sans)' }}
          >
            Solo logit-lens decode of each layer in the final window (12L / 512d)
          </text>
          <text
            transform={`translate(-42,${innerH / 2}) rotate(-90)`}
            textAnchor="middle"
            fill="var(--muted)"
            style={{ font: '500 11.5px var(--sans)' }}
          >
            Validation NLL (lower is better)
          </text>

          {/* Dashed reference lines for actual combined model outputs */}
          <line
            x1={0}
            x2={innerW}
            y1={yScale(stdOut)}
            y2={yScale(stdOut)}
            stroke="var(--muted)"
            strokeOpacity={0.5}
            strokeDasharray="4 4"
          />
          <text
            x={innerW + 8}
            y={yScale(stdOut)}
            dy="0.32em"
            fill="var(--muted)"
            style={{ font: '500 11px var(--sans)' }}
          >
            {stdOut.toFixed(2)} · Standard output
          </text>

          <line
            x1={0}
            x2={innerW}
            y1={yScale(lnrOut)}
            y2={yScale(lnrOut)}
            stroke="var(--c3)"
            strokeWidth={1.75}
            strokeDasharray="5 3"
          />
          <text
            x={innerW + 8}
            y={yScale(lnrOut)}
            dy="0.32em"
            fill="var(--c3)"
            style={{ font: '650 11px var(--sans)' }}
          >
            {lnrOut.toFixed(2)} · Combined readout
          </text>

          {/* Standard solo trajectory */}
          <path d={line(stdPts) ?? ''} fill="none" stroke="var(--c2)" strokeWidth={2.2} />
          {stdPts.map((pt) => (
            <g key={`s-${pt.l}`}>
              <circle
                cx={xScale(pt.l)}
                cy={yScale(pt.y)}
                r={4.5}
                fill="var(--bg)"
                stroke="var(--c2)"
                strokeWidth={2.2}
              />
              <text
                x={xScale(pt.l)}
                y={yScale(pt.y) - 10}
                textAnchor="middle"
                fill="var(--c2)"
                style={{ font: '600 10.5px var(--mono)' }}
              >
                {pt.y.toFixed(2)}
              </text>
            </g>
          ))}

          {/* Last-N readout solo trajectory */}
          <path d={line(lnrPts) ?? ''} fill="none" stroke="var(--c1)" strokeWidth={2.6} />
          {lnrPts.map((pt) => (
            <g key={`l-${pt.l}`}>
              <circle
                cx={xScale(pt.l)}
                cy={yScale(pt.y)}
                r={5}
                fill="var(--c1)"
                stroke="var(--bg)"
                strokeWidth={1.5}
              />
              <text
                x={xScale(pt.l)}
                y={pt.l === '11' ? yScale(pt.y) - 11 : yScale(pt.y) + 17}
                textAnchor="middle"
                fill="var(--c1)"
                style={{ font: '650 10.5px var(--mono)' }}
              >
                {pt.y.toFixed(2)}
              </text>
            </g>
          ))}

          {/* Callout highlighting layer 11 specialization */}
          <text
            x={innerW + 8}
            y={yScale(lnrLens['11'])}
            dy="0.32em"
            fill="var(--c1)"
            style={{ font: '650 11px var(--sans)' }}
          >
            3.06 · Layer 11 solo
          </text>
          <text
            x={innerW + 8}
            y={yScale(lnrLens['11']) + 15}
            fill="var(--muted)"
            style={{ font: '400 10.5px var(--sans)' }}
          >
            (specializes for router)
          </text>
        </g>
      </svg>
    </div>
  );
}
