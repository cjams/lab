# 002: Last-N Layer Attention Readout

Testing whether attending over the last $N$ residual states $[h_{L-N+1}, \dots, h_L]$—rather than
reading solely from the final layer $h_L$—improves next-token prediction and rescues tokens where
the logit lens peaks early and degrades in the final layers.

## Phase A: Frozen Pretrained Backbone

Given a frozen pretrained model (default: `google/gemma-3-1b-pt`), we cache the last $N_{\max}$
`resid_post` states `[n_seqs, seq, n_layers, d_model]` and train lightweight readout heads feeding
into the frozen `final_norm` and `lm_head`.

### Readout Variants

1. `last_layer` — unmodified $h_L$ baseline (0 trainable parameters).
2. `static_mix` — learned scalar softmax weights over the last $N$ residual states.
3. `pseudo_query` — AttnRes-style fixed learned query vector attending over RMSNorm'd last-$N$
   residual states.
4. `dynamic_depth_route` — dynamic query from $h_L$, content+depth keys from the last $N$ layers,
   pure routing (identity values; weighted sum of the residual slices per head).
5. `dynamic_depth_gated` — same dynamic query/keys, with learned $W_V$ subspace read and
   zero-initialized residual output projection $h_L + W_O\,\text{Attn}(Q, K, V)$.
6. `seq_depth` — 2D causal Sequence x Depth attention: queries from $h_{L, t}$ attend over both
   causal past tokens $s \le t$ (with RoPE) and the last $N$ layers (with learned depth offsets),
   written back via a zero-initialized residual projection.

Running `dynamic_depth_gated` and `seq_depth` with `N = 1` serves as a parameter-matched adapter
control to isolate gains from earlier layers vs. extra readout capacity.

## Usage

```sh
# Quick smoke test (small sequence count, N=1,2,4)
uv run python experiments/002_last_n_layer_attention/run.py \
    --model google/gemma-3-1b-pt \
    --n-train 128 --n-val 64 --seq-len 256 \
    --window-sizes 1 2 4 \
    --steps 200

# Full Phase A sweep (N=1,2,4,8 across all readout heads)
uv run python experiments/002_last_n_layer_attention/run.py \
    --model google/gemma-3-1b-pt \
    --n-train 1024 --n-val 256 --seq-len 256 \
    --window-sizes 1 2 4 8 \
    --steps 600
```

Outputs are written to `runs/002_last_n_layer_attention/`.
