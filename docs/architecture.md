# Architecture

WSN stacks four-block macros with pre-RMSNorm residual connections around each sequence mixer and SwiGLU MLP. Outer macros use `GGWS` and the middle macro uses `GGES` (`wsn.models.wsn_layout(repeats)`):

- 4 blocks (1 macro): `GGES`
- 8 blocks (2 macros): `GGWSGGES`
- 12 blocks (3 macros): `GGWSGGESGGWS`
- 20 blocks (5 macros): `GGWSGGWSGGESGGWSGGWS`

Each letter selects one mixer type:

- `G` (`wsn.models.GatedDeltaNet`): depthwise causal conv (`k = 4`) + SiLU, L2-normalized queries and keys, scalar decay $\alpha_t \in (0, 1)$, reflection-capable write step $\beta_t \in (0, 2)$, per-head RMSNorm, and SiLU output gate.
- `W` (`wsn.ledger.LedgerAttention(overwrite_only=True)`): causal attention with coupled fourth-power write-key supersession and monotonic KV eviction.
- `E` (`wsn.ledger.LedgerAttention`): full Ledger attention combining coupled supersession with $\mathrm{SO}(8)$ Householder value transport driven from raw input embeddings. Placing a single `E` block in the middle macro preserves exact non-abelian frame tracking without paying Householder scan cost in every macro.
- `S` (`wsn.models.SlidingWindowAttention`): depthwise causal conv (`k = 4`), Conv-NoPE grouped-query attention (4:1 KV sharing when $H \ge 8$ and $4 \mid H$, 2:1 for other even $H$, 1:1 for odd $H$), configurable causal window (`window = 8192` default, or smaller bounded windows such as `512` for fixed-memory ring-buffer decode), and sigmoid output gate.

## 1. Gated DeltaNet (`G`)

Per head $h$, the recurrent state $S_t \in \mathbb{R}^{d_h \times d_h}$ updates via:

$$
S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \qquad o_t = S_t^\top q_t
$$

where $q_t, k_t$ are L2-normalized, $\beta_t = 2\sigma(b_t) \in (0, 2)$, and $\log \alpha_t = -e^{A_h}\,\mathrm{softplus}(a_t + b^{\mathrm{dt}}_h) \le 0$. Allowing $\beta_t > 1$ gives $(I - \beta_t k_t k_t^\top)$ negative eigenvalues (Householder reflections), which lets fixed-size state track parity and finite-group permutations.

During training, sequences split into chunks of length $C$ via the WY representation. Solving one unit lower-triangular system per chunk:

$$
A_n = I + \mathrm{diag}(\beta_n)\,\bigl((K_n K_n^\top) \odot D^{\mathrm{strict}}_n\bigr), \qquad A_n [U^{(0)}_n, W_n] = \bigl[\mathrm{diag}(\beta_n) V_n,\; \mathrm{diag}(\beta_n e^{g_n}) K_n\bigr]
$$

reduces the cross-chunk recurrence to $L/C$ matrix steps:

$$
U_n = U^{(0)}_n - W_n S_n, \qquad S_{n+1} = e^{g_{\mathrm{last}, n}} S_n + K^{\mathrm{dec},\top}_n U_n
$$

## 2. Ledger Attention (`W` and `E`)

Standard causal attention appends every token to the KV cache and leaves stored values static. Ledger attention adds query-independent overwriting (`W` and `E`) and orthogonal frame transport (`E`).

### 2.1 Coupled Supersession

Each token $t$ outputs a unit write-address vector $w_t \in \mathbb{S}^{d_w - 1}$ ($d_w = 32$) and a write/overwrite logit $\ell_t \in \mathbb{R}$ with gate $\alpha_t = \sigma(\ell_t) \in (0, 1)$. A later write at step $l > j$ decays entry $j$ using the fourth-power positive cosine kernel $\kappa_{lj} = \mathrm{clip}(w_l \cdot w_j, 0, 1)^4$:

$$
\log r_{ij} = \log \alpha_j + \sum_{j < l \le i} \log\bigl(1 - \mathrm{clip}(\alpha_l \kappa_{lj},\; 0,\; 1 - 10^{-6})\bigr)
$$

The survival log-prior $\log r_{ij} \le 0$ adds directly to the attention logit:

$$
a_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_h}} + \log r_{ij}, \qquad p_{ij} = \mathrm{softmax}_{j \le i}(a_{ij})
$$

Setting $\alpha_l \to 1$ with orthogonal addresses ($w_l \cdot w_j \le 0$) gives $\log r_{ij} = 0$, recovering plain causal softmax attention. Because every overwrite term is non-positive, $r_{ij}$ decreases monotonically with $i$: once a cached key drops below a threshold $\tau$ during decoding, it can never recover and is evicted permanently.

### 2.2 $\mathrm{SO}(8)$ Frame Transport (`E`)

Each token $t$ projects two raw pairs $(\tilde{a}_{t,p}, \tilde{b}_{t,p}) \in \mathbb{R}^8 \times \mathbb{R}^8$ ($p \in \{0, 1\}$) from raw input embeddings. Weights initialize with $\tilde{b}_{t,p} = \tilde{a}_{t,p}$ so $T_t = I$. `ConstantLerp` damps the second raw projection toward the first with zero extra parameters before L2-normalization onto $\mathbb{S}^7$:

$$
\tilde{b}^{\mathrm{eff}}_{t,p} = \tilde{a}_{t,p} + c\,(\tilde{b}_{t,p} - \tilde{a}_{t,p}), \qquad a_{t,p} = \frac{\tilde{a}_{t,p}}{\|\tilde{a}_{t,p}\|_2}, \qquad b_{t,p} = \frac{\tilde{b}^{\mathrm{eff}}_{t,p}}{\|\tilde{b}^{\mathrm{eff}}_{t,p}\|_2}, \qquad c = 0.35
$$

Composing the two unit-normal reflection pairs gives an element of $\mathrm{SO}(8)$:

$$
T_t = \prod_{p=0}^{1} (I - 2 a_{t,p} a_{t,p}^\top)(I - 2 b_{t,p} b_{t,p}^\top) \in \mathrm{SO}(8)
$$

The inclusive prefix product $P_t = T_t T_{t-1} \cdots T_0 \in \mathrm{SO}(8)$ defines the frame at step $t$. Writing the first $d_t = 8$ value channels in base coordinates $P_j^\top v_j^{[:8]}$ and rotating the attended sum back into the reader's frame gives exact relative transport across any interval:

$$
y^{\mathrm{rot}}_i = P_i \left(\sum_{j \le i} p_{ij} P_j^\top v_j^{[:8]} + f_h\right) = \sum_{j \le i} p_{ij} (T_i \cdots T_{j+1}) v_j^{[:8]} + P_i f_h
$$

where $f_h \in \mathbb{R}^8$ is a per-head frame probe. A per-head sigmoid gate $g^{\mathrm{tr}}_i \in (0, 1)$ blends $y^{\mathrm{rot}}_i$ with the untransported read $y^{\mathrm{plain}}_i = \sum_{j \le i} p_{ij} v_j^{[:8]}$ on the first 8 channels while leaving channels $8 \dots d_h - 1$ unchanged.

### 2.3 Multi-Token Events (`PhraseEventModel`)

For tasks where state-transition commands span multiple tokens (such as `SET`/`MOVE` vs `RAW` queries sharing operand tokens in `wsn/data/compositional.py`), `wsn/ledger.py` provides an optional `PhraseEncoder` (causal width-4 SwiGLU conv over raw embeddings) paired with `EventGatedLerp`:

$$
\tilde{b}^{\mathrm{eff}}_{t,p} = \tilde{a}_{t,p} + 0.70\,\sigma\bigl(g(z^{\mathrm{ev}}_t)\bigr)\,(\tilde{b}_{t,p} - \tilde{a}_{t,p})
$$

At initialization the effective damping before L2-normalization is $0.35$, while non-event tokens can close the gate toward identity.

## 3. Conv-NoPE GQA (`S`)

`SlidingWindowAttention` applies a width-4 depthwise causal conv to the packed `qkv` projection (no positional embeddings), splits into $H$ query heads and $H_{\mathrm{kv}}$ key/value heads, computes causal attention over the last $W$ tokens, and applies a sigmoid output gate. At `window = 8192`, contexts up to 8K attend globally with 4:1 KV sharing; lowering `window` (e.g. `512`) bounds both compute to $O(L W)$ and decode KV memory to a fixed circular ring buffer of $W$ slots.
