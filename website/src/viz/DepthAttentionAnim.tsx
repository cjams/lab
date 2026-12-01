// Clean static dark-theme macro architecture diagram showing how
// Multi-Head Depth Attention fits onto a standard Transformer:
//   - Bottom-to-top flow with a dedicated RESIDUAL STREAM lane on the right
//   - Standard Transformer blocks branching out to the left and merging at (+)
//   - Last N = 4 (+) residual states tapping out to the left into Depth Attention
//   - Per-token query Q_t branching from the final layer (+)
//   - Routed output re-entering the right lane before Norm -> Unembed.

const LAYER_TAGS = ['L-3', 'L-2', 'L-1', 'L'] as const;
const TAP_COLORS = ['var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c1)'] as const;

function roundedPath(pts: [number, number][], radius = 10): string {
  if (pts.length < 2) return '';
  let d = `M ${pts[0][0]} ${pts[0][1]}`;

  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1];
    const curr = pts[i];
    const next = pts[i + 1];

    const v1x = prev[0] - curr[0];
    const v1y = prev[1] - curr[1];
    const v2x = next[0] - curr[0];
    const v2y = next[1] - curr[1];

    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);
    const r = Math.min(radius, l1 / 2, l2 / 2);

    const p1x = curr[0] + (v1x / l1) * r;
    const p1y = curr[1] + (v1y / l1) * r;
    const p2x = curr[0] + (v2x / l2) * r;
    const p2y = curr[1] + (v2y / l2) * r;

    d += ` L ${p1x} ${p1y} Q ${curr[0]} ${curr[1]} ${p2x} ${p2y}`;
  }

  const last = pts[pts.length - 1];
  d += ` L ${last[0]} ${last[1]}`;
  return d;
}

export default function DepthAttentionAnim() {
  const W = 580;
  const H = 560;

  // Residual stream highway on the right (bottom -> top)
  const laneX = 468;
  const embedY = 520;
  const normY = 82;
  const unembedY = 34;

  // Last N = 4 standard Transformer blocks branching to the left of laneX
  const blockX = 256;
  const blockW = 128;
  const blockH = 28;
  const blockCentersY = [444, 386, 328, 270] as const;
  const plusY = blockCentersY.map((cy) => cy - 26); // [418, 360, 302, 244]
  const branchOutY = blockCentersY.map((cy) => cy + 20); // [464, 406, 348, 290]

  // Multi-head Depth Attention block after the Transformer stack, before Norm/Unembed
  const daX = 60;
  const daY = 120;
  const daW = 288;
  const daH = 74;
  const daOutY = daY + daH / 2;

  // 4 clean nested vertical tap rails on the left feeding K, V into Depth Attention
  const tapX = [88, 114, 140, 166] as const;
  const qX = 304;

  return (
    <div
      style={{
        maxWidth: 620,
        marginInline: 'auto',
      }}
    >
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: 'block', userSelect: 'none' }}
        role="img"
        aria-label="Bottom-to-top Transformer diagram with right-hand residual stream lane, standard blocks on the left, and multi-head depth attention tapping the last 4 layers before final norm and unembedding"
      >
        {/* Right-hand residual stream lane backdrop */}
        <rect
          x={laneX - 28}
          y={14}
          width={56}
          height={H - 28}
          rx={12}
          fill="var(--surface)"
          fillOpacity={0.55}
          stroke="var(--grid)"
          strokeOpacity={0.6}
          strokeDasharray="3 4"
        />

        {/* Main vertical residual highway: Embed -> final block (+) */}
        <line
          x1={laneX}
          y1={embedY - 15}
          x2={laneX}
          y2={plusY[3]}
          stroke="var(--ink)"
          strokeOpacity={0.6}
          strokeWidth={2.5}
        />

        {/* Faint dotted bypass between final (+) and Depth Attention re-entry */}
        <line
          x1={laneX}
          y1={plusY[3] - 11}
          x2={laneX}
          y2={daOutY + 12}
          stroke="var(--grid)"
          strokeWidth={1.5}
          strokeDasharray="3 4"
        />

        {/* Norm -> Unembed */}
        <line
          x1={laneX}
          y1={normY - 15}
          x2={laneX}
          y2={unembedY + 16}
          stroke="var(--ink)"
          strokeOpacity={0.7}
          strokeWidth={2.5}
        />
        <polygon
          points={`${laneX - 4.5},${unembedY + 21} ${laneX + 4.5},${unembedY + 21} ${laneX},${unembedY + 14}`}
          fill="var(--ink)"
          fillOpacity={0.8}
        />

        {/* Lower stack ellipsis */}
        {[482, 491, 500].map((dy) => (
          <circle key={dy} cx={laneX} cy={dy} r={2.2} fill="var(--muted)" />
        ))}

        {/* Standard Transformer blocks branching to the left */}
        {blockCentersY.map((cy, idx) => {
          const by = cy - blockH / 2;
          const bCenterX = blockX + blockW / 2;

          const inPts: [number, number][] = [
            [laneX, branchOutY[idx]],
            [bCenterX, branchOutY[idx]],
            [bCenterX, by + blockH],
          ];
          const outPts: [number, number][] = [
            [bCenterX, by],
            [bCenterX, plusY[idx]],
            [laneX - 11, plusY[idx]],
          ];

          return (
            <g key={`blk-${idx}`}>
              <path
                d={roundedPath(inPts, 9)}
                fill="none"
                stroke="var(--muted)"
                strokeOpacity={0.55}
                strokeWidth={1.6}
              />
              <path
                d={roundedPath(outPts, 9)}
                fill="none"
                stroke="var(--muted)"
                strokeOpacity={0.55}
                strokeWidth={1.6}
              />

              <rect
                x={blockX}
                y={by}
                width={blockW}
                height={blockH}
                rx={6}
                fill="var(--surface-elevated)"
                stroke="var(--grid)"
                strokeWidth={1.25}
              />
              <text
                x={bCenterX}
                y={cy + 0.5}
                textAnchor="middle"
                dominantBaseline="middle"
                fill="var(--ink)"
                style={{ font: '500 11.5px var(--mono)' }}
              >
                Transformer Block
              </text>

              {/* (+) residual merge */}
              <circle
                cx={laneX}
                cy={plusY[idx]}
                r={10}
                fill="var(--bg)"
                stroke="var(--ink)"
                strokeOpacity={0.75}
                strokeWidth={1.5}
              />
              <text
                x={laneX}
                y={plusY[idx] + 0.5}
                textAnchor="middle"
                dominantBaseline="middle"
                fill="var(--ink)"
                style={{ font: '600 13px var(--mono)' }}
              >
                +
              </text>

              <text
                x={laneX + 16}
                y={plusY[idx] + 0.5}
                dominantBaseline="middle"
                fill={idx === 3 ? 'var(--ink)' : 'var(--muted)'}
                style={{ font: `${idx === 3 ? 650 : 500} 10px var(--mono)` }}
              >
                {LAYER_TAGS[idx]}
              </text>
            </g>
          );
        })}

        {/* 4 nested residual taps (K, V) from the last N=4 (+) junctions into Depth Attention */}
        {plusY.map((py, lIdx) => {
          const rx = tapX[lIdx];
          const color = TAP_COLORS[lIdx];
          const pts: [number, number][] = [
            [laneX - 11, py],
            [rx, py],
            [rx, daY + daH],
          ];
          return (
            <g key={`tap-${lIdx}`}>
              <path
                d={roundedPath(pts, 10)}
                fill="none"
                stroke={color}
                strokeOpacity={0.72}
                strokeWidth={1.8}
              />
              <polygon
                points={`${rx - 3.5},${daY + daH + 6} ${rx + 3.5},${daY + daH + 6} ${rx},${daY + daH}`}
                fill={color}
              />
            </g>
          );
        })}

        {/* Per-token dynamic Query rail (Q_t) from the final layer (+) */}
        <path
          d={roundedPath(
            [
              [laneX - 11, plusY[3]],
              [qX, plusY[3]],
              [qX, daY + daH],
            ],
            10,
          )}
          fill="none"
          stroke="var(--ink)"
          strokeOpacity={0.85}
          strokeWidth={1.8}
          strokeDasharray="5 3"
        />
        <polygon
          points={`${qX - 3.5},${daY + daH + 6} ${qX + 3.5},${daY + daH + 6} ${qX},${daY + daH}`}
          fill="var(--ink)"
        />
        <text
          x={qX + 10}
          y={daY + daH + 22}
          textAnchor="start"
          fill="var(--ink)"
          style={{ font: '600 10.5px var(--mono)' }}
        >
          Q_t (h_L)
        </text>

        {/* Multi-Head Depth Attention Block */}
        <rect
          x={daX}
          y={daY}
          width={daW}
          height={daH}
          rx={10}
          fill="var(--surface-elevated)"
          stroke="var(--c1)"
          strokeOpacity={0.85}
          strokeWidth={1.7}
        />
        <text
          x={daX + daW / 2}
          y={daY + 28}
          textAnchor="middle"
          fill="var(--ink)"
          style={{ font: '650 13px var(--sans)' }}
        >
          Multi-Head Depth Attention
        </text>
        <text
          x={daX + daW / 2}
          y={daY + 48}
          textAnchor="middle"
          fill="var(--muted)"
          style={{ font: '400 11px var(--mono)' }}
        >
          H heads over N layers · identity V slices
        </text>

        {/* Output path back to right-hand residual lane -> Norm */}
        <path
          d={roundedPath(
            [
              [daX + daW, daOutY],
              [laneX, daOutY],
              [laneX, normY + 15],
            ],
            10,
          )}
          fill="none"
          stroke="var(--c1)"
          strokeWidth={2.4}
        />
        <polygon
          points={`${laneX - 4.5},${normY + 20} ${laneX + 4.5},${normY + 20} ${laneX},${normY + 13}`}
          fill="var(--c1)"
        />

        {/* Bottom: Embed */}
        <rect
          x={laneX - 52}
          y={embedY - 14}
          width={104}
          height={28}
          rx={6}
          fill="var(--surface-elevated)"
          stroke="var(--grid)"
          strokeWidth={1.25}
        />
        <text
          x={laneX}
          y={embedY + 0.5}
          textAnchor="middle"
          dominantBaseline="middle"
          fill="var(--ink)"
          style={{ font: '600 11.5px var(--mono)' }}
        >
          Embed
        </text>

        {/* Top: Norm */}
        <rect
          x={laneX - 52}
          y={normY - 14}
          width={104}
          height={28}
          rx={6}
          fill="var(--surface-elevated)"
          stroke="var(--grid)"
          strokeWidth={1.25}
        />
        <text
          x={laneX}
          y={normY + 0.5}
          textAnchor="middle"
          dominantBaseline="middle"
          fill="var(--ink)"
          style={{ font: '600 11.5px var(--mono)' }}
        >
          Norm
        </text>

        {/* Top: Unembed */}
        <rect
          x={laneX - 52}
          y={unembedY - 14}
          width={104}
          height={28}
          rx={6}
          fill="var(--surface-elevated)"
          stroke="var(--grid)"
          strokeWidth={1.25}
        />
        <text
          x={laneX}
          y={unembedY + 0.5}
          textAnchor="middle"
          dominantBaseline="middle"
          fill="var(--ink)"
          style={{ font: '600 11.5px var(--mono)' }}
        >
          Unembed
        </text>
      </svg>
    </div>
  );
}
