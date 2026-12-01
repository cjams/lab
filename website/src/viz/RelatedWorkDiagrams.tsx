// Static side-by-side architectural schematic comparing Kimi's Block AttnRes (arXiv:2603.15031)
// and Google's DeepCrossAttention (arXiv:2502.06785, GRN-v3 + Fig. 4).
// Bottom-to-top flow matching DepthAttentionAnim.tsx.

export default function RelatedWorkDiagrams() {
  const W = 744;
  const H = 432;

  return (
    <div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: 'block', userSelect: 'none' }}
        role="img"
        aria-label="Side-by-side comparison of Block AttnRes (left) attending over block sums via softmax before each sublayer, and DeepCrossAttention (right) gating per-layer diffs into Q, K, and V via three GRN-v3 modules."
      >
        <defs>
          <marker id="rw-arr-c2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--c2)" />
          </marker>
          <marker id="rw-arr-c3" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--c3)" />
          </marker>
          <marker id="rw-arr-muted" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 7 4 L 0 7 z" fill="var(--muted)" />
          </marker>
        </defs>

        {/* Center vertical divider */}
        <line x1={372} y1={14} x2={372} y2={H - 14} stroke="var(--grid)" strokeWidth={1} strokeDasharray="3 4" />

        {/* ================================================================= */}
        {/* LEFT PANEL: Kimi Block AttnRes (x = 0..360)                       */}
        {/* ================================================================= */}
        <g>
          <text x={184} y={22} textAnchor="middle" fill="var(--ink)" style={{ font: '700 13px var(--sans)' }}>
            Block AttnRes (Kimi)
          </text>
          <text x={184} y={38} textAnchor="middle" fill="var(--c2)" style={{ font: '500 10px var(--mono)' }}>
            1 static w_l / sublayer · softmax (Σ = 1)
          </text>

          {/* Top output arrow + label */}
          <line x1={310} y1={116} x2={310} y2={78} stroke="var(--c2)" strokeWidth={1.6} markerEnd="url(#rw-arr-c2)" />
          <text x={296} y={70} textAnchor="end" fill="var(--ink)" style={{ font: '650 10.5px var(--mono)' }}>
            b_n^(i+1)
          </text>
          <text x={296} y={84} textAnchor="end" fill="var(--muted)" style={{ font: '400 9.5px var(--sans)' }}>
            (added to stack at block end)
          </text>

          {/* Left history rail carrying [b_0, b_1, b_2] up to AttnRes (MLP) */}
          <path
            d="M 56 336 L 56 182 L 88 182"
            fill="none"
            stroke="var(--muted)"
            strokeWidth={1.35}
            markerEnd="url(#rw-arr-muted)"
          />
          <text x={48} y={260} textAnchor="end" fill="var(--muted)" style={{ font: '500 9px var(--mono)' }}>
            b_0..b_2
          </text>

          {/* Right partial-sum vertical lane */}
          {/* b_n^i up into first (+) */}
          <line
            x1={310}
            y1={354}
            x2={310}
            y2={252}
            stroke="var(--c2)"
            strokeWidth={1.5}
            strokeDasharray="4 3"
            markerEnd="url(#rw-arr-c2)"
          />
          {/* First (+) at (310, 238): b_n^i + Δattn */}
          <circle cx={310} cy={238} r={10} fill="var(--bg)" stroke="var(--c2)" strokeWidth={1.6} />
          <text x={310} y={242} textAnchor="middle" fill="var(--c2)" style={{ font: '700 13px var(--mono)' }}>
            +
          </text>

          {/* Updated partial sum goes up to second (+) AND branches left into AttnRes (MLP) */}
          <line
            x1={310}
            y1={228}
            x2={310}
            y2={142}
            stroke="var(--c2)"
            strokeWidth={1.5}
            strokeDasharray="4 3"
            markerEnd="url(#rw-arr-c2)"
          />
          <line
            x1={310}
            y1={182}
            x2={282}
            y2={182}
            stroke="var(--c2)"
            strokeWidth={1.5}
            strokeDasharray="4 3"
            markerEnd="url(#rw-arr-c2)"
          />

          {/* Second (+) at (310, 128): + Δmlp */}
          <circle cx={310} cy={128} r={10} fill="var(--bg)" stroke="var(--c2)" strokeWidth={1.6} />
          <text x={310} y={132} textAnchor="middle" fill="var(--c2)" style={{ font: '700 13px var(--mono)' }}>
            +
          </text>

          {/* MLP box */}
          <rect x={112} y={112} width={148} height={32} rx={7} fill="var(--surface)" stroke="var(--grid)" strokeWidth={1.25} />
          <text x={186} y={132} textAnchor="middle" fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
            MLP
          </text>
          <line x1={260} y1={128} x2={297} y2={128} stroke="var(--muted)" strokeWidth={1.4} markerEnd="url(#rw-arr-muted)" />
          <text x={278} y={122} textAnchor="middle" fill="var(--muted)" style={{ font: '500 9px var(--mono)' }}>
            Δmlp
          </text>

          {/* AttnRes (MLP) router */}
          <rect x={92} y={166} width={186} height={32} rx={8} fill="var(--surface-elevated)" stroke="var(--c2)" strokeWidth={1.6} />
          <text x={185} y={180} textAnchor="middle" fill="var(--ink)" style={{ font: '650 10.5px var(--sans)' }}>
            AttnRes (α_mlp)
          </text>
          <text x={185} y={192} textAnchor="middle" fill="var(--muted)" style={{ font: '400 8.8px var(--mono)' }}>
            softmax(w_mlp · Norm(V&apos;))
          </text>
          <line x1={186} y1={166} x2={186} y2={148} stroke="var(--c2)" strokeWidth={1.5} markerEnd="url(#rw-arr-c2)" />

          {/* Self-Attention box */}
          <rect x={112} y={222} width={148} height={32} rx={7} fill="var(--surface)" stroke="var(--grid)" strokeWidth={1.25} />
          <text x={186} y={242} textAnchor="middle" fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
            Self-Attention
          </text>
          <line x1={260} y1={238} x2={297} y2={238} stroke="var(--muted)" strokeWidth={1.4} markerEnd="url(#rw-arr-muted)" />
          <text x={278} y={232} textAnchor="middle" fill="var(--muted)" style={{ font: '500 9px var(--mono)' }}>
            Δattn
          </text>

          {/* AttnRes (Attn) router */}
          <rect x={92} y={282} width={186} height={32} rx={8} fill="var(--surface-elevated)" stroke="var(--c2)" strokeWidth={1.6} />
          <text x={185} y={296} textAnchor="middle" fill="var(--ink)" style={{ font: '650 10.5px var(--sans)' }}>
            AttnRes (α_attn)
          </text>
          <text x={185} y={308} textAnchor="middle" fill="var(--muted)" style={{ font: '400 8.8px var(--mono)' }}>
            softmax(w_attn · Norm(V))
          </text>
          <line x1={186} y1={282} x2={186} y2={258} stroke="var(--c2)" strokeWidth={1.5} markerEnd="url(#rw-arr-c2)" />

          {/* Collector bus from stack to AttnRes (Attn) */}
          <line x1={56} y1={336} x2={310} y2={336} stroke="var(--muted)" strokeWidth={1.35} />
          {[56, 136, 216].map((cx) => (
            <line key={`lb-${cx}`} x1={cx} y1={354} x2={cx} y2={336} stroke="var(--muted)" strokeWidth={1.35} />
          ))}
          <line x1={185} y1={336} x2={185} y2={318} stroke="var(--c2)" strokeWidth={1.5} markerEnd="url(#rw-arr-c2)" />

          {/* Bottom stack V: [emb, blk_1, blk_2, partial] */}
          <rect x={20} y={354} width={72} height={32} rx={6} fill="var(--surface)" stroke="var(--muted)" strokeWidth={1.2} />
          <text x={56} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10.5px var(--mono)' }}>
            emb (b_0)
          </text>

          <rect x={100} y={354} width={72} height={32} rx={6} fill="var(--surface)" stroke="var(--c2)" strokeWidth={1.3} />
          <text x={136} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10.5px var(--mono)' }}>
            blk_1
          </text>

          <rect x={180} y={354} width={72} height={32} rx={6} fill="var(--surface)" stroke="var(--c2)" strokeWidth={1.3} />
          <text x={216} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10.5px var(--mono)' }}>
            blk_2
          </text>

          <rect
            x={262}
            y={354}
            width={92}
            height={32}
            rx={6}
            fill="var(--surface)"
            stroke="var(--c2)"
            strokeWidth={1.3}
            strokeDasharray="4 2.5"
          />
          <text x={308} y={374} textAnchor="middle" fill="var(--c2)" style={{ font: '600 10px var(--mono)' }}>
            partial b_n^i
          </text>

          <text x={186} y={406} textAnchor="middle" fill="var(--muted)" style={{ font: '500 9.5px var(--sans)' }}>
            Stack V: embedding + block sums + intra-block partial
          </text>
          <text x={186} y={420} textAnchor="middle" fill="var(--muted)" style={{ font: '400 9px var(--mono)' }}>
            blk_k = Σ (Δattn + Δmlp) inside block k
          </text>
        </g>

        {/* ================================================================= */}
        {/* RIGHT PANEL: Google DeepCrossAttention (x = 384..744)             */}
        {/* ================================================================= */}
        <g>
          <text x={562} y={22} textAnchor="middle" fill="var(--ink)" style={{ font: '700 13px var(--sans)' }}>
            DeepCrossAttention (Google)
          </text>
          <text x={562} y={38} textAnchor="middle" fill="var(--c3)" style={{ font: '500 10px var(--mono)' }}>
            3 GRN-v3 gates (Q, K, V) · ReLU (unnormalized)
          </text>

          {/* Top (+) producing pure diff_l = Δattn + Δmlp (NO v_in skip!) */}
          <circle cx={556} cy={80} r={10} fill="var(--bg)" stroke="var(--c3)" strokeWidth={1.6} />
          <text x={556} y={84} textAnchor="middle" fill="var(--c3)" style={{ font: '700 13px var(--mono)' }}>
            +
          </text>
          <line x1={556} y1={70} x2={556} y2={52} stroke="var(--c3)" strokeWidth={1.6} markerEnd="url(#rw-arr-c3)" />
          <text x={572} y={64} textAnchor="start" fill="var(--ink)" style={{ font: '650 10.5px var(--mono)' }}>
            diff_l = Δattn + Δmlp
          </text>
          <text x={572} y={77} textAnchor="start" fill="var(--muted)" style={{ font: '400 9.5px var(--sans)' }}>
            (appended to G; no v skip)
          </text>

          {/* Left bypass: Δattn around MLP straight into top (+) */}
          <path
            d="M 556 206 L 444 206 L 444 80 L 542 80"
            fill="none"
            stroke="var(--c3)"
            strokeWidth={1.45}
            markerEnd="url(#rw-arr-c3)"
          />
          <text x={438} y={142} textAnchor="end" fill="var(--c3)" style={{ font: '500 9.5px var(--mono)' }}>
            Δattn
          </text>

          {/* Right bypass: v_in skips around Attention into MLP input (+) */}
          <path
            d="M 652 268 L 704 268 L 704 180 L 570 180"
            fill="none"
            stroke="var(--muted)"
            strokeWidth={1.4}
            strokeDasharray="4 3"
            markerEnd="url(#rw-arr-muted)"
          />
          <text x={710} y={226} textAnchor="start" fill="var(--muted)" style={{ font: '500 9.5px var(--mono)' }}>
            v
          </text>

          {/* MLP box */}
          <rect x={480} y={114} width={152} height={32} rx={7} fill="var(--surface)" stroke="var(--grid)" strokeWidth={1.25} />
          <text x={556} y={134} textAnchor="middle" fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
            MLP
          </text>
          <line x1={556} y1={114} x2={556} y2={94} stroke="var(--c3)" strokeWidth={1.5} markerEnd="url(#rw-arr-c3)" />
          <text x={564} y={106} textAnchor="start" fill="var(--muted)" style={{ font: '500 9px var(--mono)' }}>
            Δmlp
          </text>

          {/* (+) before MLP: v + Δattn */}
          <circle cx={556} cy={180} r={10} fill="var(--bg)" stroke="var(--muted)" strokeWidth={1.5} />
          <text x={556} y={184} textAnchor="middle" fill="var(--ink)" style={{ font: '700 13px var(--mono)' }}>
            +
          </text>
          <line x1={556} y1={170} x2={556} y2={150} stroke="var(--muted)" strokeWidth={1.45} markerEnd="url(#rw-arr-muted)" />
          <text x={566} y={162} textAnchor="start" fill="var(--muted)" style={{ font: '400 9px var(--mono)' }}>
            v + Δattn
          </text>

          {/* Masked Multi-Head Cross-Attention box */}
          <rect x={436} y={222} width={240} height={32} rx={7} fill="var(--surface)" stroke="var(--grid)" strokeWidth={1.25} />
          <text x={556} y={242} textAnchor="middle" fill="var(--ink)" style={{ font: '600 11.5px var(--sans)' }}>
            Masked Multi-Head Attention
          </text>
          <line x1={556} y1={222} x2={556} y2={194} stroke="var(--c3)" strokeWidth={1.5} markerEnd="url(#rw-arr-c3)" />

          {/* 3 independent GRN-v3 gate modules (Q, K, V) */}
          {[
            { cx: 460, title: 'GRN_Q', port: 'q' },
            { cx: 556, title: 'GRN_K', port: 'k' },
            { cx: 652, title: 'GRN_V', port: 'v' },
          ].map((g) => (
            <g key={g.title}>
              <rect
                x={g.cx - 40}
                y={282}
                width={80}
                height={32}
                rx={7}
                fill="var(--surface-elevated)"
                stroke="var(--c3)"
                strokeWidth={1.6}
              />
              <text x={g.cx} y={296} textAnchor="middle" fill="var(--ink)" style={{ font: '650 10.5px var(--mono)' }}>
                {g.title}
              </text>
              <text x={g.cx} y={308} textAnchor="middle" fill="var(--muted)" style={{ font: '400 8.5px var(--mono)' }}>
                ReLU gate
              </text>
              <line
                x1={g.cx}
                y1={282}
                x2={g.cx}
                y2={258}
                stroke="var(--c3)"
                strokeWidth={1.5}
                markerEnd="url(#rw-arr-c3)"
              />
              <text x={g.cx - 8} y={272} textAnchor="end" fill="var(--c3)" style={{ font: '600 9.5px var(--mono)' }}>
                {g.port}
              </text>
              <line
                x1={g.cx}
                y1={336}
                x2={g.cx}
                y2={318}
                stroke="var(--c3)"
                strokeWidth={1.45}
                markerEnd="url(#rw-arr-c3)"
              />
            </g>
          ))}

          {/* Collector bus from stack G to all 3 GRN-v3 gates */}
          <line x1={432} y1={336} x2={682} y2={336} stroke="var(--muted)" strokeWidth={1.35} />
          {[432, 512, 594, 682].map((cx) => (
            <line key={`rb-${cx}`} x1={cx} y1={354} x2={cx} y2={336} stroke="var(--muted)" strokeWidth={1.35} />
          ))}

          {/* Bottom stack G: [emb, diff_1, diff_2, diff_{l-1}] */}
          <rect x={396} y={354} width={72} height={32} rx={6} fill="var(--surface)" stroke="var(--muted)" strokeWidth={1.2} />
          <text x={432} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10.5px var(--mono)' }}>
            emb
          </text>

          <rect x={476} y={354} width={72} height={32} rx={6} fill="var(--surface)" stroke="var(--c3)" strokeWidth={1.3} />
          <text x={512} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10.5px var(--mono)' }}>
            diff_1
          </text>

          <rect x={558} y={354} width={72} height={32} rx={6} fill="var(--surface)" stroke="var(--c3)" strokeWidth={1.3} />
          <text x={594} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10.5px var(--mono)' }}>
            diff_2
          </text>

          <rect x={640} y={354} width={84} height={32} rx={6} fill="var(--surface)" stroke="var(--c3)" strokeWidth={1.3} />
          <text x={682} y={374} textAnchor="middle" fill="var(--ink)" style={{ font: '600 10px var(--mono)' }}>
            diff_(l-1)
          </text>

          <text x={560} y={406} textAnchor="middle" fill="var(--muted)" style={{ font: '500 9.5px var(--sans)' }}>
            Stack G: embedding + individual layer diffs
          </text>
          <text x={560} y={420} textAnchor="middle" fill="var(--muted)" style={{ font: '400 9px var(--mono)' }}>
            diff_k = Δattn_k + Δmlp_k (excluding v_in)
          </text>
        </g>
      </svg>
    </div>
  );
}
