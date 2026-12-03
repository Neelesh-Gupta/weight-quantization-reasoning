# %% Setup: installs (only if missing), imports, seeds
# Tested with numpy 2.0.2 to 2.4.6 and matplotlib 3.8.4 to 3.11.2: identical results.
# Google Colab already ships both, so this line normally installs nothing and needs no runtime restart.
%pip install -q "numpy>=2.0" "matplotlib>=3.8"
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

SEED = 0
np.random.seed(SEED)
rng = np.random.default_rng(SEED)
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.figsize": (8, 3.6), "figure.dpi": 120,
                     "axes.spines.top": False, "axes.spines.right": False})
print(f"numpy {np.__version__} | matplotlib {matplotlib.__version__} | seed={SEED}")

# %% Quantize and dequantize a weight matrix to INT8 and INT4
def quantize(w: np.ndarray, bits: int, group_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric absmax quantization. Returns integer codes and one scale (Δ) per group."""
    qmax = 2 ** (bits - 1) - 1                      # INT8 -> 127, INT4 -> 7
    flat = w.reshape(-1, group_size) if group_size else w.reshape(1, -1)
    scale = np.abs(flat).max(axis=1, keepdims=True) / qmax   # Δ: the grid's step size
    codes = np.clip(np.round(flat / scale), -qmax, qmax)
    return codes, scale

def fake_quant(w: np.ndarray, bits: int, group_size: int | None = None) -> np.ndarray:
    """Quantize then dequantize: the float weights a low-bit model effectively uses."""
    codes, scale = quantize(w, bits, group_size)
    return (codes * scale).reshape(w.shape)

W = rng.normal(0.0, 0.02, size=(512, 2048))         # a typical-looking LLM weight matrix
for bits in (8, 4):
    codes, delta = quantize(W, bits)
    err = np.abs(W - fake_quant(W, bits))
    print(f"INT{bits}: levels={len(np.unique(codes)):3d}  Δ={delta.item():.5f}  "
          f"max|err|={err.max():.5f} <= Δ/2={delta.item() / 2:.5f}: {err.max() <= delta.item() / 2 + 1e-12}  "
          f"MSE={np.mean(err ** 2):.2e}")

fig, ax = plt.subplots()
ax.hist(W.ravel(), bins=200, density=True, alpha=0.5, label="original (BF16-like)")
vals, counts = np.unique(fake_quant(W, 4), return_counts=True)
ax.vlines(vals, 0, counts / counts.max() * ax.get_ylim()[1], colors="crimson", label="INT4 grid (bar height = count)")
ax.set(xlabel="weight value", ylabel="density", title="16-bit weights collapse onto 15 INT4 levels")
ax.legend(); plt.show()

# %% One outlier channel vs per-tensor and group-wise INT4
W_out = W.copy()
W_out[:, 7] *= 20                                    # one input channel 20x larger, like an LLM outlier feature
normal = np.ones_like(W, dtype=bool); normal[:, 7] = False

def report(name: str, w_hat: np.ndarray, delta: float) -> tuple[float, float]:
    mse = np.mean((W_out[normal] - w_hat[normal]) ** 2)        # error on the *ordinary* weights
    zeroed = np.mean(w_hat[normal] == 0) * 100
    print(f"{name:<32} Δ={delta:.4f}  ordinary weights -> 0: {zeroed:5.1f}%  MSE={mse:.2e}")
    return mse, zeroed

_, d_clean = quantize(W, 4)
_, d_out = quantize(W_out, 4)
print(f"outlier stretched per-tensor Δ by {d_out.item() / d_clean.item():.1f}x\n")
cases = {
    "clean, per-tensor INT4": (fake_quant(W, 4), d_clean.item()),
    "outlier, per-tensor INT4": (fake_quant(W_out, 4), d_out.item()),
    "outlier, group-wise INT4 (g=128)": (fake_quant(W_out, 4, 128), np.median(quantize(W_out, 4, 128)[1])),
}
results = {k: report(k, w_hat, d) for k, (w_hat, d) in cases.items()}   # g=128 row shows the median Δ

fig, (a1, a2) = plt.subplots(1, 2)
labels, colors = ["clean\nper-tensor", "outlier\nper-tensor", "outlier\ngroup-wise g=128"], ["grey", "crimson", "seagreen"]
a1.bar(labels, [m for m, _ in results.values()], color=colors)
a1.set(yscale="log", ylabel="MSE on ordinary weights (log)")
a2.bar(labels, [z for _, z in results.values()], color=colors)
a2.set(ylabel="% ordinary weights rounded to 0")
for a in (a1, a2): a.tick_params(axis="x", labelsize=8)
fig.suptitle("One outlier channel vs. INT4 scaling granularity"); fig.tight_layout(); plt.show()

# %% Error accumulation through a 24-layer toy stack
DEPTH, DIM = 24, 512
layers = [rng.normal(0.0, np.sqrt(2.0 / DIM), size=(DIM, DIM)) for _ in range(DEPTH)]  # He init keeps norms stable
x0 = rng.normal(size=(64, DIM))

def run_stack(ws: list[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    """Linear + ReLU blocks; returns the hidden state after every layer."""
    states = []
    for w in ws:
        x = np.maximum(x @ w, 0.0)
        states.append(x)
    return states

ref = run_stack(layers, x0)
curves = {}
for bits in (8, 4):
    q_states = run_stack([fake_quant(w, bits, 128) for w in layers], x0)
    curves[bits] = [np.linalg.norm(q - r) / np.linalg.norm(r) for q, r in zip(q_states, ref)]
    print(f"INT{bits} (g=128) relative error: layer 1 = {curves[bits][0]:.3f}, "
          f"layer 12 = {curves[bits][11]:.3f}, layer 24 = {curves[bits][-1]:.3f}")

fig, ax = plt.subplots()
for bits, c in zip((8, 4), ("steelblue", "crimson")):
    ax.plot(range(1, DEPTH + 1), curves[bits], marker="o", ms=3, color=c, label=f"INT{bits}")
ax.set(yscale="log", xlabel="layer", ylabel="relative error vs. full precision (log)",
       title="Rounding noise compounds with depth")
ax.legend(); plt.show()

# %% Reasoning-chain compounding
steps = np.arange(1, 41)
for p in (0.99, 0.97, 0.95):
    print(f"per-step accuracy {p:.2f}: " + "  ".join(f"n={n:2d} -> {p ** n:5.1%}" for n in (5, 10, 20, 40)))

fig, ax = plt.subplots()
for p, c in zip((0.99, 0.97, 0.95), ("steelblue", "orange", "crimson")):
    ax.plot(steps, p ** steps, color=c, label=f"p = {p}")
ax.axvline(20, ls="--", color="grey", lw=1)
ax.set(xlabel="number of reasoning steps n", ylabel="P(whole chain correct) = pⁿ",
       title="Small per-step losses become large chain failures")
ax.legend(); plt.show()

# %% Memory and bandwidth arithmetic
BANDWIDTH_TB_S, GPU_GB = 3.35, 80             # H100 SXM: HBM3 bandwidth and capacity
formats = {"FP16": 16, "FP8": 8, "INT4 (g=128)": 4 + 16 / 128}   # group-wise adds one FP16 scale per 128 weights

print(f"{'model':>5} {'format':>13} {'weights GB':>11} {'fits 80 GB?':>12} {'max tok/s @ batch 1':>20}")
for params_b in (7, 13, 70):
    for fmt, bits in formats.items():
        gb = params_b * 1e9 * bits / 8 / 1e9
        tok_s = BANDWIDTH_TB_S * 1e12 / (gb * 1e9)   # each new token reads every weight once
        print(f"{params_b:>4}B {fmt:>13} {gb:>11.1f} {'yes' if gb < GPU_GB else 'NO':>12} {tok_s:>20.0f}")
print("\n(weights only: the KV cache and activations need room on top of this)")

# %% Toy QAT with a straight-through estimator vs PTQ
data_rng = np.random.default_rng(1)
X = data_rng.normal(size=(2048, 8))                  # toy regression task from a random "teacher" network
teacher = [data_rng.normal(0, 1.2 / np.sqrt(m), (m, n)) for m, n in ((8, 32), (32, 1))]
y = np.tanh(X @ teacher[0]) @ teacher[1] + 0.01 * data_rng.normal(size=(2048, 1))
X_tr, y_tr, X_te, y_te = X[:1536], y[:1536], X[1536:], y[1536:]
QAT_BITS = 4

def forward(ws: list[np.ndarray], bs: list[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    acts = [x]
    for i, (w, b) in enumerate(zip(ws, bs)):
        z = acts[-1] @ w + b
        acts.append(np.tanh(z) if i < len(ws) - 1 else z)
    return acts

def train(bits: int | None, steps: int = 800, lr: float = 3e-3) -> tuple[list, list]:
    init = np.random.default_rng(2)
    sizes = [8, 64, 64, 1]
    ws = [init.normal(0, 1 / np.sqrt(m), (m, n)) for m, n in zip(sizes, sizes[1:])]   # FP32 master weights
    bs = [np.zeros(n) for n in sizes[1:]]
    params = ws + bs
    m1, m2 = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        wq = [fake_quant(w, bits) if bits else w for w in ws]     # forward pass sees the INT grid
        acts = forward(wq, bs, X_tr)
        g = 2 * (acts[-1] - y_tr) / len(X_tr)
        grads_w, grads_b = [], []
        for i in reversed(range(len(wq))):
            if i < len(wq) - 1:
                g = g * (1 - acts[i + 1] ** 2)
            grads_w.insert(0, acts[i].T @ g); grads_b.insert(0, g.sum(0))
            g = g @ wq[i].T
        # STE: treat round() as identity, so dL/dW_quant is applied straight to the master weights
        for p, gr, a, b_ in zip(params, grads_w + grads_b, m1, m2):
            a[:] = 0.9 * a + 0.1 * gr; b_[:] = 0.999 * b_ + 0.001 * gr ** 2
            p -= lr * (a / (1 - 0.9 ** t)) / (np.sqrt(b_ / (1 - 0.999 ** t)) + 1e-8)
    return ws, bs

def test_mse(ws: list, bs: list, bits: int | None) -> float:
    wq = [fake_quant(w, bits) if bits else w for w in ws]
    return float(np.mean((forward(wq, bs, X_te)[-1] - y_te) ** 2))

fp_ws, fp_bs = train(bits=None)
qat_ws, qat_bs = train(bits=QAT_BITS)
scores = {"FP32 baseline": test_mse(fp_ws, fp_bs, None),
          f"PTQ INT{QAT_BITS} (round after training)": test_mse(fp_ws, fp_bs, QAT_BITS),
          f"QAT INT{QAT_BITS} (STE, fake-quant in loop)": test_mse(qat_ws, qat_bs, QAT_BITS)}
for k, v in scores.items():
    print(f"{k:<38} test MSE = {v:.4f}   ({v / scores['FP32 baseline']:.1f}x baseline)")

fig, ax = plt.subplots()
ax.bar(["FP32\nbaseline", f"PTQ\nINT{QAT_BITS}", f"QAT\nINT{QAT_BITS}"], list(scores.values()),
       color=["grey", "crimson", "seagreen"])
ax.set(ylabel="test MSE", title="Training with the grid in the loop recovers most of the loss")
plt.show()

# %% Sensitivity scan then mixed-precision allocation
N_LAYERS, D, ALPHA = 12, 512, 0.2
stack = [rng.normal(0.0, np.sqrt(2.0 / D), size=(D, D)) for _ in range(N_LAYERS)]
x_in = rng.normal(size=(64, D))

def run_residual(ws: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    """Transformer-shaped toy: input projection -> residual blocks -> output head."""
    h = x @ ws[0]                                   # "embedding": on the direct path
    for w in ws[1:-1]:
        h = h + ALPHA * np.maximum(h @ w, 0.0)      # middle blocks write small updates to a residual stream
    return h @ ws[-1]                               # "LM head": on the direct path

ref_out = run_residual(stack, x_in)

def stack_error(bits_per_layer: list[int | None]) -> float:
    ws = [w if b is None else fake_quant(w, b, 128) for w, b in zip(stack, bits_per_layer)]
    out = run_residual(ws, x_in)
    return float(np.linalg.norm(out - ref_out) / np.linalg.norm(ref_out))

# 1) sensitivity: push ONE layer to INT3, keep the rest in full precision
sens = [stack_error([3 if j == i else None for j in range(N_LAYERS)]) for i in range(N_LAYERS)]
# 2) same 4.0-bit average budget: 2 layers @ 8, 2 @ 4, 8 @ 3 = 48 bits = 12 x 4
order = np.argsort(sens)[::-1]
alloc = [3] * N_LAYERS
for rank, i in enumerate(order[:4]):
    alloc[i] = 8 if rank < 2 else 4
print("sensitivity (INT3, one layer):", " ".join(f"{s:.3f}" for s in sens))
print("mixed bits per layer:         ", alloc, f"avg = {np.mean(alloc):.2f}")
print(f"uniform INT4 output error = {stack_error([4] * N_LAYERS):.3f}")
print(f"mixed    (avg 4 bits)     = {stack_error(alloc):.3f}")

fig, ax = plt.subplots()
bar_colors = {8: "seagreen", 4: "orange", 3: "crimson"}
ax.bar(range(N_LAYERS), sens, color=[bar_colors[b] for b in alloc])
for b, c in bar_colors.items():
    ax.bar(0, 0, color=c, label=f"assigned INT{b}")
ax.set_xticks(range(N_LAYERS), ["emb"] + [str(i) for i in range(1, N_LAYERS - 1)] + ["head"])
ax.set(yscale="log", xlabel="layer", ylabel="output error, only this layer INT3 (log)",
       title="Sensitivity scan decides where the bits go")
ax.legend(); plt.show()
