# Weight quantization and reasoning

AI language models store what they learned as billions of numbers called weights. **Quantization** stores each weight with fewer bits, so the model takes less memory and runs faster. The price is that every weight gets rounded. This code measures that rounding with small experiments: how big it is, how it spreads through a network, and how to reduce the damage.

It is plain NumPy on made-up (random) weights. No AI model is downloaded and no GPU is needed.

## What the code does

1. Rounds a set of weights to 8 and 4 bits and measures the error.
2. Shows how one oversized weight column can ruin 4-bit rounding, and how to contain it.
3. Shows small errors adding up, across layers and across reasoning steps.
4. Works out how much memory a model needs and how fast it could run on one GPU.
5. Tests two fixes: training with the rounding switched on, and giving more bits to the layers that need them.

## Blog post

[If Weight Quantization Degrades Reasoning, Why Is It the Industry Standard for LLM Scaling?](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/weight-quantization-reasoning/)

## Words used here

| Word | Meaning |
|---|---|
| Weight | One of the numbers a model learned. |
| FP32, FP16, BF16 | Number formats with a decimal point, using 32 or 16 bits. Very precise. |
| FP8 | The same idea with only 8 bits. |
| INT8, INT4, INT3 | Whole-number formats with 8, 4 or 3 bits. INT4 has only 16 possible values. This code uses 15 of them, from −7 to 7. |
| Grid, Δ (delta) | The allowed values, evenly spaced. Δ is the gap between two neighbors. |
| Per-tensor | One Δ for the whole set of weights. |
| Group-wise (g=128) | One Δ for every 128 weights. |
| Outlier | A value far bigger than the rest. |
| MSE | Mean squared error: the average of the squared mistakes. Smaller is better. |
| Relative error | Size of the mistake divided by size of the correct answer. 0.5 means off by half. |
| PTQ | Post-training quantization: train first, round afterwards. |
| QAT | Quantization-aware training: round during training, so the model learns to cope. |
| STE | Straight-through estimator: a trick that lets training pass through the rounding step. |
| KV cache | Extra memory a model uses to remember the text so far. |
| Token | A piece of text, about a word or part of a word. |

## How it works

![Bit layouts of FP32, BF16, FP16, FP8, INT8 and INT4, with the memory a 70B model needs in each](results/number-formats.png)

*Each box is one bit. Gray is the sign, blue sets the size range, orange holds the detail and green is a plain whole number. Fewer boxes mean less memory: a model with 70 billion weights goes from 280 GB in FP32 to 35 GB in INT4. The 35 GB leaves out the extra Δ values, which part 6 counts. This is a diagram, not a measurement.*

![Weights on a number line snapping to a grid at 8, 4 and 2 bits](results/quant-grid-snap.gif)

*Each green dot is one of 60 random weights. The red lines are the allowed values. When a dot snaps to the nearest line, the yellow streak is its rounding error. At 8 bits the streaks are too small to see. At 2 bits only three values are left and most dots land on 0. This is an illustration made from random numbers.*

## What each part of the code does

### Part 1: Setup

Loads NumPy and matplotlib and fixes the random seed at 0, so every run gives the same numbers.

### Part 2: Round the weights

Makes 512 × 2048 random weights, rounds them to INT8 and INT4, and checks a rule: no weight should move by more than half a grid gap (Δ/2).

![Bell curve of weights with red spikes at the INT4 values](results/int4_grid_on_bell_curve_weights.png)

*Blue is the spread of the original weights, a smooth bell curve. Each red spike is one allowed INT4 value, and its height shows how many weights landed there. The scale of the spikes is adjusted to fit the plot, so compare them only with each other. Values at the far ends are used so rarely that their spikes are too short to see. Measured data.*

**Result:** the rule holds for both.

| Format | Values used | Δ | Largest error | MSE |
|---|---|---|---|---|
| INT8 | 235 | 0.00079 | 0.00039 | 5.16e-08 |
| INT4 | 15 | 0.01428 | 0.00714 | 1.70e-05 |

INT4's gap is about 18 times wider than INT8's (worked out from the table).

### Part 3: One outlier column

Makes one column of weights 20 times bigger, then measures what happens to all the *other* weights.

![One growing outlier widens the INT4 grid until ordinary weights collapse to 0](results/outlier-stretch.gif)

*Green dots are ordinary weights and red lines are the allowed INT4 values. The pink weight is the outlier, which grows from 0.05 to 1.0 and back. The biggest weight sets the gap, so the lines spread apart. The share of ordinary weights rounded to 0 climbs from 22% to 100%. This is an illustration with 40 random weights, separate from the measurement below.*

![Bar charts of error and share of weights rounded to 0, for three setups](results/outlier_damage_per_tensor_vs_group_wise.png)

*Left: error on the ordinary weights, on a log scale, where equal steps up mean equal multiples. Right: the share of ordinary weights rounded to 0. Gray has no outlier, red has the outlier with one shared Δ, and green has the outlier with a Δ for every 128 weights. Red is far worse in both charts. Measured data.*

**Result:** with one shared Δ, the outlier wipes out every ordinary weight. Small groups fix it.

| Setup | Δ | Ordinary weights rounded to 0 | MSE |
|---|---|---|---|
| No outlier, one Δ | 0.0143 | 27.9% | 1.70e-05 |
| Outlier, one Δ | 0.2148 | 100.0% | 4.01e-04 |
| Outlier, one Δ per 128 weights | 0.0081 (middle value) | 19.0% | 1.57e-05 |

### Part 4: Errors through 24 layers

Sends 64 random inputs through 24 random layers, once with exact weights and once with rounded weights, and compares the results after every layer.

![Relative error after each of 24 layers for INT8 and INT4](results/rounding_error_growth_over_24_layers.png)

*Left to right is the layer number. Height is the relative error, on a log scale. Blue is INT8 and red is INT4. Both rise quickly at first and then more slowly, and INT4 stays more than ten times higher. Measured data.*

**Result:** INT4 ends up off by almost half.

| Format | After layer 1 | After layer 12 | After layer 24 |
|---|---|---|---|
| INT8 | 0.006 | 0.023 | 0.032 |
| INT4 | 0.115 | 0.393 | 0.477 |

### Part 5: Errors over a chain of reasoning steps

Pure arithmetic. If each step is right with chance p, and steps don't affect each other, then n steps are all right with chance pⁿ.

![Curves of whole-chain accuracy against number of steps](results/chain_accuracy_vs_number_of_steps.png)

*Left to right is the number of steps. Height is the chance that every step is right. Blue is 99% per step, orange 97% and red 95%. The dashed line marks 20 steps, where the three are already far apart. Calculated from the formula, not measured on a model.*

![Two 20-step chains, one at 99% per step and one at 97%](results/chain-compounding.png)

*Each circle is one reasoning step. At 99% per step the 20-step chain is right 82% of the time. At 97% it is right 54% of the time. The three red circles only stand for mistakes: at 97% you would expect fewer than one in 20 steps. This is an illustration.*

**Result:** a small loss per step becomes a big loss overall.

| Right per step | 5 steps | 10 steps | 20 steps | 40 steps |
|---|---|---|---|---|
| 0.99 | 95.1% | 90.4% | 81.8% | 66.9% |
| 0.97 | 85.9% | 73.7% | 54.4% | 29.6% |
| 0.95 | 77.4% | 59.9% | 35.8% | 12.9% |

### Part 6: Memory and speed

Works out how much memory the weights need, and a speed limit for writing one reply at a time. Each new token means reading every weight once, so the limit is how fast memory can be read. It uses the numbers of one NVIDIA H100 SXM GPU: 80 GB of memory, read at 3.35 TB per second.

![Three 80 GB GPUs holding a 13B FP16, a 70B INT4 and a 70B FP16 model](results/scale-bet.png)

*Each black box is one 80 GB GPU. Blue is a 13B model in FP16 (26 GB), green is a 70B model in INT4 (36 GB), and red is a 70B model in FP16 (140 GB), which overflows the card. The memory and speed figures come from this part's table. The line saying the bigger 4-bit model usually wins comes from a paper (Dettmers & Zettlemoyer, 2022), not from this code.*

**Result:** a 70B model fits on the card in FP8 or INT4, but not in FP16.

| Model | Format | Weights (GB) | Fits in 80 GB? | Speed limit (tokens per second) |
|---|---|---|---|---|
| 7B | FP16 | 14.0 | yes | 239 |
| 7B | FP8 | 7.0 | yes | 479 |
| 7B | INT4 (g=128) | 3.6 | yes | 928 |
| 13B | FP16 | 26.0 | yes | 129 |
| 13B | FP8 | 13.0 | yes | 258 |
| 13B | INT4 (g=128) | 6.7 | yes | 500 |
| 70B | FP16 | 140.0 | **no** | 24 |
| 70B | FP8 | 70.0 | yes | 48 |
| 70B | INT4 (g=128) | 36.1 | yes | 93 |

These count weights only. The KV cache and other working memory need room on top. The 24 for 70B FP16 ignores the fact that it doesn't fit.

### Part 7: Round after training, or during it?

Trains a small network on a made-up task twice from the same starting point: once normally, and once with INT4 rounding switched on (QAT). It then compares the normal model, the normal model rounded afterwards (PTQ), and the QAT model.

![Pipelines for PTQ and QAT](results/ptq-vs-qat.png)

*Top: PTQ finishes training, then rounds. Bottom: QAT rounds inside the training loop. It keeps a precise copy of the weights, updates that copy, and repeats. This is a diagram of how the two methods are usually done on big models. The code here rounds in the simplest way, without GPTQ, AWQ or calibration samples.*

![Staircase rounding in the forward pass and a flat slope of 1 in the backward pass](results/qat-ste.gif)

*Top: rounding turns a smooth line into a green staircase. Bottom: the true slope of a staircase is 0 (gray), which would stop learning. The STE pretends the slope is 1 (yellow). This is an illustration using 3 bits.*

![A precise weight drifts upward while its rounded copy jumps between grid values](results/qat-master-weights.gif)

*The blue dot is the precise weight. The red circle is its rounded copy, which is what the model uses. The blue dot moves in small steps, and the red circle jumps from 0 to 0.25 to 0.5. The orange bar is the error, which falls to 0 when the red circle reaches its target of 0.5. This is an illustration with one weight.*

![Bar chart of test error for FP32, PTQ INT4 and QAT INT4](results/ptq_vs_qat_test_error.png)

*Height is the error on test data the network never trained on. Gray is the normal model, red is rounded after training and green is rounded during training. Measured data from one training run each.*

**Result:** rounding during training removes most of the damage.

| Model | Test MSE | Compared with normal |
|---|---|---|
| Normal (FP32) | 0.0031 | 1.0x |
| PTQ INT4 | 0.0294 | 9.5x |
| QAT INT4 | 0.0052 | 1.7x |

### Part 8: Give more bits to the layers that need them

Builds a 12-layer toy network, rounds one layer at a time to INT3 to see how much each one matters, then shares out bits with an average of 4 per layer.

![Bar chart of each layer's sensitivity, colored by the bits it was given](results/layer_sensitivity_and_bit_allocation.png)

*Each bar is one layer. Its height is the output error when only that layer is rounded to INT3, on a log scale. Green layers got 8 bits, orange got 4 and red got 3. The first layer ("emb") and the last ("head") matter most. Measured data.*

![A 32-block transformer colored by bits per layer](results/mixed-precision-map.png)

*The same idea drawn for a big model. Green parts (the input and output) keep 16 or 8 bits, orange blocks get 8 and red blocks get 4 or 3. The purple arrow is the main path the data follows. This is an illustration of a typical plan, not a measurement.*

**Result:** the same average number of bits, with less error.

| Plan | Average bits | Output error |
|---|---|---|
| INT4 everywhere | 4.00 | 0.157 |
| Mixed: 8, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 8 | 4.00 | 0.116 |

That is about 26% less error (worked out from the table).

## Where these formats are used

![Cloud, self-hosted and on-device formats](results/deployment-spectrum.png)

*Left to right, memory shrinks and so do the bits. Cloud services lean on FP8 and 4-bit floating-point formats, self-hosted models on INT4, and laptops and phones on 4-bit files. This is a summary from the blog post, not something the code measures.*

## Limits

- The weights are random numbers and the networks are toys. No real language model was tested.
- Each experiment was run with one fixed seed. Other seeds would give somewhat different numbers.
- The outlier is planted by hand and is cruder than the ones in real models.
- The 24-layer network has no shortcuts or normalization. Real models have both, and they soften the error growth a lot.
- The step-by-step formula assumes steps are independent. Real reasoning steps are not.
- The speed figures are upper limits from arithmetic, not timings.
- The PTQ here is plain rounding with one Δ for each weight matrix. Methods such as GPTQ and AWQ do better.
- In part 8, layers differ only because of where they sit. Real layers have to be measured one by one.
- Part 8 shares out the bits but doesn't train with them.
- The code doesn't test whether a bigger 4-bit model beats a smaller 16-bit one. The blog post takes that from published research.

## Files

| Path | What it is |
|---|---|
| `weight_quantization_reasoning.ipynb` | The notebook, already run, with all outputs |
| `weight_quantization_reasoning.py` | The same code as text, split into parts with `# %%` |
| `results/weight_quantization_reasoning_outputs.txt` | Everything the notebook printed |
| `results/` | All plots, diagrams and animations |
| `animations/` | Code for the four animations and source files for the diagrams |
| `requirements.txt` | Python packages needed |

## Run it

You need Python 3.10 or newer.

```bash
pip install numpy matplotlib jupyter
jupyter notebook weight_quantization_reasoning.ipynb
```

Run the parts in order, because later ones use earlier ones. The whole run takes about one to two minutes, nearly all of it in part 7. It also works in Google Colab's free tier with the default CPU setting.

The `.py` file has one notebook-only line (`%pip`), so open it in an editor that understands `# %%` cells, such as VS Code. Running it with plain Python stops at that line.

The saved outputs used NumPy 2.3.3 and matplotlib 3.10.8. NumPy 2.0.2 to 2.4.6 with matplotlib 3.8.4 to 3.11.2 printed the same numbers.

To make an animation again, you also need Manim and LaTeX:

```bash
pip install -r requirements.txt
manim render -qm animations/quant_grid_snap.py QuantGridSnap
```
