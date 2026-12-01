import { useEffect, useMemo, useState } from 'react';
import * as d3 from 'd3';

// Interactive Phase B training curves (12L / 512d, 64M params, 30M tokens on 2x GB10).
// Switch X-axis between Wall-clock (min), Compute (PFLOPs), and Tokens (M) to compare
// last_n_readout against standard, Block AttnRes, and full-stack sliding_mh_attnres.

type XAxisMode = 'wall' | 'flops' | 'tokens';
type MetricMode = 'nll' | 'top1';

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

const SERIES = [
  { key: 'last_n_readout', label: 'Last-N readout (ours)', color: 'var(--c1)', dash: '' },
  { key: 'last_n_readout_rot', label: 'Last-N + orth. rot', color: 'var(--c4)', dash: '4 3' },
  { key: 'block_attnres', label: 'Block AttnRes (Kimi)', color: 'var(--c2)', dash: '' },
  { key: 'dca', label: 'DCA (Google)', color: 'var(--c3)', dash: '' },
  { key: 'standard', label: 'Standard', color: 'var(--muted)', dash: '5 4' },
  { key: 'sliding_mh_attnres', label: 'Sliding MH (all layers)', color: 'var(--c5)', dash: '2 3' },
] as const;

export default function PhaseBCurves() {
  const [data, setData] = useState<LayerAttnData | null>(null);
  const [xAxis, setXAxis] = useState<XAxisMode>('wall');
  const [metric, setMetric] = useState<MetricMode>('nll');
  const [hoverStep, setHoverStep] = useState<number>(916);

  useEffect(() => {
    fetch('/data/layer_attn.json')
      .then((r) => r.json())
      .then((d: LayerAttnData) => setData(d))
      .catch(() => {});
  }, []);

  const W = 740;
  const H = 350;
  const margin = { top: 20, right: 170, bottom: 44, left: 56 };
  const innerW = W - margin.left - margin.right;
  const innerH = H - margin.top - margin.bottom;

  const getX = (p: HistoryPoint) => {
    if (xAxis === 'wall') return p.train_wall_sec / 60;
    if (xAxis === 'flops') return p.cum_flops / 1e15;
    return p.tokens_seen / 1e6;
  };

  const getY = (p: HistoryPoint) => (metric === 'nll' ? p.val_nll : p.val_top1 * 100);

  const computed = useMemo(() => {
    if (!data) return null;

    // Exclude step 1 (~10.5 NLL init) so the chart zooms cleanly into steps 150..916
    const seriesPts = SERIES.map((s) => {
      const pts = data.phase_b_12l[s.key].history.filter((p) => p.step >= 150);
      return { ...s, pts };
    });

    const allPts = seriesPts.flatMap((s) => s.pts);
    const xMax = d3.max(allPts, getX) ?? 1;
    const xMin = 0;

    const yMinRaw = d3.min(allPts, getY) ?? 2.7;
    const yMaxRaw = d3.max(allPts, getY) ?? 4.5;
    const yPad = (yMaxRaw - yMinRaw) * 0.08;

    const xScale = d3.scaleLinear().domain([xMin, xMax * 1.03]).range([0, innerW]);
    const yScale = d3
      .scaleLinear()
      .domain([yMinRaw - yPad, yMaxRaw + yPad])
      .range([innerH, 0]);

    const lineGen = d3
      .line<HistoryPoint>()
      .x((p) => xScale(getX(p)))
      .y((p) => yScale(getY(p)))
      .curve(d3.curveMonotoneX);

    return { seriesPts, xScale, yScale, lineGen };
  }, [data, xAxis, metric, innerW, innerH]);

  if (!computed || !data) {
    return (
      <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--muted)', fontSize: '0.875rem' }}>
        Loading Phase B training curves...
      </div>
    );
  }

  const { seriesPts, xScale, yScale, lineGen } = computed;
  const xTicks = xScale.ticks(6);
  const yTicks = yScale.ticks(5);

  const xLabel =
    xAxis === 'wall'
      ? 'Training wall-clock time on GB10 (minutes)'
      : xAxis === 'flops'
        ? 'Cumulative training compute (PFLOPs)'
        : 'Tokens seen (millions)';

  const yLabel = metric === 'nll' ? 'Validation NLL (lower is better)' : 'Validation Top-1 accuracy (%)';

  // Readout values at hovered step
  const steps = seriesPts[0].pts.map((p) => p.step);

  // De-overlap endpoint labels vertically
  const endLabels = seriesPts
    .map((s) => {
      const last = s.pts[s.pts.length - 1];
      return {
        key: s.key,
        label: s.label,
        color: s.color,
        x: xScale(getX(last)),
        y: yScale(getY(last)),
        valStr: metric === 'nll' ? last.val_nll.toFixed(3) : `${(last.val_top1 * 100).toFixed(1)}%`,
      };
    })
    .sort((a, b) => a.y - b.y);

  for (let i = 1; i < endLabels.length; i++) {
    if (endLabels[i].y - endLabels[i - 1].y < 16) {
      endLabels[i].y = endLabels[i - 1].y + 16;
    }
  }

  // Matched wall-clock reference at 16.8 min (when last_n_readout finishes 30M tokens)
  const matchedWallMin = 1010.2 / 60;

  return (
    <div>
      {/* Controls */}
      <div className="viz-controls" style={{ justifyContent: 'space-between' }}>
        <div className="segmented" role="group" aria-label="X-axis scale">
          <button type="button" aria-pressed={xAxis === 'wall'} onClick={() => setXAxis('wall')}>
            Wall-clock (min)
          </button>
          <button type="button" aria-pressed={xAxis === 'flops'} onClick={() => setXAxis('flops')}>
            FLOPs (PF)
          </button>
          <button type="button" aria-pressed={xAxis === 'tokens'} onClick={() => setXAxis('tokens')}>
            Tokens (M)
          </button>
        </div>

        <div className="segmented" role="group" aria-label="Metric">
          <button type="button" aria-pressed={metric === 'nll'} onClick={() => setMetric('nll')}>
            Val NLL
          </button>
          <button type="button" aria-pressed={metric === 'top1'} onClick={() => setMetric('top1')}>
            Top-1 accuracy
          </button>
        </div>
      </div>

      {/* Live step readout strip */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '0.4rem 1.15rem',
          padding: '0.5rem 0.75rem',
          marginBottom: '0.65rem',
          borderRadius: 8,
          background: 'var(--surface)',
          border: '1px solid var(--grid)',
          fontSize: '0.82rem',
          fontFamily: 'var(--sans)',
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        <span style={{ color: 'var(--muted)', fontWeight: 600 }}>Step {hoverStep}:</span>
        {seriesPts.map((s) => {
          const pt = s.pts.find((p) => p.step === hoverStep) ?? s.pts[s.pts.length - 1];
          return (
            <span key={s.key} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: '50%',
                  background: s.color,
                  display: 'inline-block',
                }}
              />
              <span style={{ color: 'var(--muted)' }}>{s.label.split(' ')[0]}:</span>
              <span style={{ color: 'var(--ink)', fontWeight: 600 }}>
                {metric === 'nll' ? pt.val_nll.toFixed(4) : `${(pt.val_top1 * 100).toFixed(2)}%`}
              </span>
              <span style={{ color: 'var(--muted)', fontSize: '0.78rem' }}>
                ({(pt.train_wall_sec / 60).toFixed(1)}m)
              </span>
            </span>
          );
        })}
      </div>

      {/* Main SVG plot */}
      <div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
          <g transform={`translate(${margin.left},${margin.top})`}>
            {/* Horizontal grid lines */}
            {yTicks.map((t) => (
              <g key={`yt-${t}`} transform={`translate(0,${yScale(t)})`}>
                <line x1={0} x2={innerW} stroke="var(--grid)" strokeOpacity={0.7} />
                <text
                  x={-10}
                  dy="0.32em"
                  textAnchor="end"
                  fill="var(--muted)"
                  style={{ font: '400 11px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
                >
                  {metric === 'nll' ? t.toFixed(2) : `${t.toFixed(0)}%`}
                </text>
              </g>
            ))}

            {/* Vertical grid lines & x ticks */}
            {xTicks.map((t) => (
              <g key={`xt-${t}`} transform={`translate(${xScale(t)},${innerH})`}>
                <line y1={0} y2={5} stroke="var(--muted)" />
                <text
                  y={18}
                  textAnchor="middle"
                  fill="var(--muted)"
                  style={{ font: '400 11px var(--mono)', fontVariantNumeric: 'tabular-nums' }}
                >
                  {t}
                </text>
              </g>
            ))}

            {/* Axis labels */}
            <text
              x={innerW / 2}
              y={innerH + 38}
              textAnchor="middle"
              fill="var(--muted)"
              style={{ font: '500 12px var(--sans)' }}
            >
              {xLabel}
            </text>
            <text
              transform={`translate(-42,${innerH / 2}) rotate(-90)`}
              textAnchor="middle"
              fill="var(--muted)"
              style={{ font: '500 12px var(--sans)' }}
            >
              {yLabel}
            </text>

            {/* Matched wall-clock annotation line */}
            {xAxis === 'wall' && (
              <g>
                <line
                  x1={xScale(matchedWallMin)}
                  x2={xScale(matchedWallMin)}
                  y1={0}
                  y2={innerH}
                  stroke="var(--c1)"
                  strokeOpacity={0.45}
                  strokeDasharray="3 3"
                />
                <text
                  x={xScale(matchedWallMin) - 6}
                  y={12}
                  textAnchor="end"
                  fill="var(--c1)"
                  style={{ font: '600 10.5px var(--sans)' }}
                >
                  16.8 min matched time
                </text>
              </g>
            )}

            {/* Series lines and interactive points */}
            {seriesPts.map((s) => (
              <g key={s.key}>
                <path
                  d={lineGen(s.pts) ?? ''}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.key === 'last_n_readout' ? 2.8 : 2}
                  strokeDasharray={s.dash || undefined}
                  strokeLinecap="round"
                  opacity={s.key === 'sliding_mh_attnres' ? 0.8 : 1}
                />
                {s.pts.map((pt) => {
                  const isSel = pt.step === hoverStep;
                  return (
                    <circle
                      key={`${s.key}-${pt.step}`}
                      cx={xScale(getX(pt))}
                      cy={yScale(getY(pt))}
                      r={isSel ? 5 : 3}
                      fill={isSel ? s.color : 'var(--bg)'}
                      stroke={s.color}
                      strokeWidth={2}
                      style={{ cursor: 'pointer', transition: 'r 140ms var(--ease)' }}
                      onMouseEnter={() => setHoverStep(pt.step)}
                    />
                  );
                })}
              </g>
            ))}

            {/* Direct right-margin endpoint labels with clean leader lines */}
            {endLabels.map((lbl) => (
              <g key={`lbl-${lbl.key}`}>
                {lbl.x < innerW - 12 && (
                  <line
                    x1={lbl.x + 6}
                    y1={lbl.y}
                    x2={innerW + 6}
                    y2={lbl.y}
                    stroke={lbl.color}
                    strokeOpacity={0.35}
                    strokeDasharray="2 3"
                  />
                )}
                <text
                  x={innerW + 10}
                  y={lbl.y}
                  dy="0.32em"
                  fill={lbl.color}
                  style={{ font: '600 11px var(--sans)', fontVariantNumeric: 'tabular-nums' }}
                >
                  {lbl.valStr} · {lbl.label.replace(' (all layers)', '').replace(' Transformer', '')}
                </text>
              </g>
            ))}

            {/* Invisible step hover columns for effortless scrubbing */}
            {steps.map((st) => {
              const refPt = seriesPts[0].pts.find((p) => p.step === st);
              if (!refPt) return null;
              return (
                <rect
                  key={`hit-${st}`}
                  x={xScale(getX(refPt)) - 14}
                  y={0}
                  width={28}
                  height={innerH}
                  fill="transparent"
                  onMouseEnter={() => setHoverStep(st)}
                />
              );
            })}
          </g>
        </svg>
      </div>
    </div>
  );
}
