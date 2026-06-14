<div align="center">

<a href="https://kncn23.github.io/#projects"><img src="assets/banner.svg" alt="micro-cnn — MNIST to NumPy CNN to INT8 to bit-exact pure-C inference" width="100%"></a>

[![Top language](https://img.shields.io/github/languages/top/KNCn23/micro-cnn?style=flat-square&labelColor=0a0e14&color=58e6d9)](https://github.com/KNCn23/micro-cnn)
![Dependencies](https://img.shields.io/badge/deps-NumPy%20%2B%20C99-7c8cff?style=flat-square&labelColor=0a0e14)
![Model size](https://img.shields.io/badge/INT8%20model-5.2%20KB-58e6d9?style=flat-square&labelColor=0a0e14)
[![License](https://img.shields.io/github/license/KNCn23/micro-cnn?style=flat-square&labelColor=0a0e14&color=8b9bb4)](LICENSE)
[![Portfolio](https://img.shields.io/badge/portfolio-kncn23.github.io-58e6d9?style=flat-square&labelColor=0a0e14)](https://kncn23.github.io)

</div>

A small, dependency-light **convolutional neural network inference engine for
the edge**. It trains a LeNet-style CNN on MNIST, quantises it to **8-bit
integers**, and runs the quantised model in **pure C** — using integer-only
arithmetic, no `malloc`, and no `libm` in the hot path, the same code you would
flash onto a Cortex-M microcontroller.

The headline property: the C engine reproduces the NumPy reference
**bit-for-bit**. Same convolutions, same fixed-point requantisation, same
rounding — every int8 logit matches exactly.

```
$ python scripts/evaluate.py
float32 accuracy : 0.9787
int8    accuracy : 0.9791
int8 model size  :   5360 bytes  (3.9x smaller than float32)

$ cd c && make run
accuracy on samples : 20/20
bit-exact vs NumPy  : PASS (0 mismatches)
```

> **Companion to [tinyml-keyword-spotting](https://github.com/KNCn23/tinyml-keyword-spotting).**
> That project quantises an MLP for audio; this one takes the next step —
> a real **convolutional** network (conv2d, ReLU, max-pool) on images, with a
> full TFLite-style integer-only quantisation scheme implemented from scratch.

---

## Table of contents

1. [Why this project](#why-this-project)
2. [Pipeline at a glance](#pipeline-at-a-glance)
3. [Install](#install)
4. [Quick start](#quick-start)
5. [The network](#the-network)
6. [How the INT8 quantisation works](#how-the-int8-quantisation-works)
7. [Why it's bit-exact](#why-its-bit-exact)
8. [Footprint](#footprint)
9. [Project layout](#project-layout)
10. [Running on a microcontroller](#running-on-a-microcontroller)

---

## Why this project

Deploying a neural network on a microcontroller is mostly a *numbers* problem:
floats are expensive, memory is tiny, and you cannot ship a 200 MB framework.
The standard answer is **post-training INT8 quantisation** — but it is easy to
treat it as a black box. This project implements the whole thing by hand so the
integer math is visible end to end:

- **Training side** — a CNN written in plain NumPy (forward *and* backward),
  no PyTorch or TensorFlow.
- **Quantisation** — symmetric int8 weights, asymmetric int8 activations,
  int32 accumulation, fixed-point requantisation. The exact TFLite recipe.
- **Deployment side** — a ~250-line C99 engine with static buffers that runs
  the quantised model and **matches the reference exactly**.

## Pipeline at a glance

```
 MNIST 28x28          NumPy CNN              INT8 PTQ                pure C
 float [0,1]   ──▶   train (no FW)   ──▶   weights: int8     ──▶   conv/pool/fc
                     ~97.9% acc            acts:    int8           int32 accum
                                           bias:    int32          fixed-point
                                                                   requantise
                                                                        │
                                              bit-exact  ◀──────────────┘
                                            (every logit equal)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # just NumPy (+ pytest)
```

MNIST is downloaded automatically on first use into `data/` (≈11 MB).
The C side needs nothing but a C99 compiler and `make`.

## Quick start

```bash
python scripts/train.py --epochs 8     # train the float CNN  -> models/cnn.npz
python scripts/evaluate.py             # float vs int8 accuracy + model size
python scripts/export_c.py             # write c/model_data.h + c/test_data.h
python scripts/demo.py                 # ASCII-render a digit and predict it

cd c && make run                       # build + run the bit-exact self-check
```

A trained model and exported headers are committed, so `cd c && make run`
works immediately after cloning — no training required.

```
$ python scripts/demo.py --index 0

      -#*+:.
      %@@@@@########*:
      :=:=*%@%@@@@%@@+
            : :::: @@=
                  -@%
                  @@-
                 +@@.
                :@@:
               =@#
              :@@:
              %@*
             #@%.
            .@@-
           +@@:
          =@@%.

true label  : 7
int8 predict: 7   OK
```

## The network

A deliberately small LeNet-style classifier — large enough to be a real CNN,
small enough to quantise cleanly and fit on an MCU:

```
input  1×28×28
  conv1   1→8,  3×3   ─ ReLU ─ maxpool 2×2     →  8×13×13
  conv2   8→16, 3×3   ─ ReLU ─ maxpool 2×2     → 16× 5× 5
  flatten                                      → 400
  dense   400→10                               → 10 logits
```

`scripts/profile.py` prints the per-layer cost:

```
layer                     params        MACs   act (B)
------------------------------------------------------
conv1 (1->8, 3x3)             80      48,672     5,408
conv2 (8->16, 3x3)         1,168     139,392     1,936
dense (400->10)            4,010       4,000        10
------------------------------------------------------
total                      5,258     192,064
```

## How the INT8 quantisation works

Each real value is `r = scale · (q − zero_point)`. For a conv/dense layer with
int8 input `qi` (scale `si`, zero-point `zi`), symmetric int8 weights `qw`
(scale `sw`, zero-point 0) and int32 bias:

```
acc   = Σ qw · (qi − zi)  +  bias_q             // int32 accumulator
out_r = si · sw · acc                            // real output
qo    = zero_point_out + requantize(acc, M)      // M = si·sw / so
```

The multiplier `M` is never used as a float on-device. It is decomposed into a
**fixed-point multiplier** `M0 ∈ [2³⁰, 2³¹)` and a shift, then applied with
gemmlowp's `SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT` — pure
integer ops with correct round-to-nearest. ReLU is *free*: post-ReLU activation
ranges calibrate the zero-point to the minimum, so negatives saturate to it.

All of this lives in [`microcnn/quantize.py`](microcnn/quantize.py) (build the
quantised model) and [`microcnn/reference.py`](microcnn/reference.py) (run it in
integer NumPy). The C in [`c/micro_cnn.c`](c/micro_cnn.c) mirrors them line for
line.

## Why it's bit-exact

Floating-point lets two "correct" implementations disagree in the last bit.
Integer math doesn't. Because the requantisation is fixed-point and the rounding
rule is identical in NumPy and C, the C engine is checked against the reference
on every exported sample — **all 10 logits per image must match exactly**, or
`make check` fails:

```
bit-exact vs NumPy  : PASS (0 mismatches)
```

This is what makes the engine trustworthy: the model you validated in Python is
*provably* the model running on the device.

## Footprint

| | float32 | int8 |
|---|---:|---:|
| Weights | 21 KB | **5.2 KB** |
| Arithmetic | FPU / soft-float | integer only |
| Peak activation buffer | — | ~5.4 KB |
| Accuracy (MNIST test) | 0.9787 | 0.9791 |

INT8 is ~4× smaller and, here, *no less accurate* — quantisation noise acts as a
mild regulariser on this model.

## Project layout

```
microcnn/
  data.py        MNIST download + IDX parsing (stdlib only)
  layers.py      Conv2D / ReLU / MaxPool / Dense — forward & backward (NumPy)
  model.py       the CNN + training loop
  quantize.py    post-training INT8 quantisation (TFLite-style)
  reference.py   integer-only inference in NumPy — the bit-exact reference
  export.py      dump weights + test vectors to C headers
scripts/         train · evaluate · export_c · demo · profile
c/
  micro_cnn.{c,h}  the inference engine (C99, no deps)
  demo.c           runs the samples + verifies bit-exactness
  model_data.h     generated: int8 weights & quantisation params
  test_data.h      generated: reference samples
tests/           pytest pipeline checks
```

## Running on a microcontroller

The engine is written for portability, not just to run on a laptop:

- **C99, no dependencies** beyond `<stdint.h>` (and `lroundf` only in the
  optional float-input helper — drop it if you quantise inputs off-device).
- **No dynamic allocation.** Scratch tensors are `static` buffers; peak RAM is
  ~5.4 KB, weights are 5.2 KB of flash/ROM.
- **Integer only** in the inference path — no FPU required.

To deploy: copy `c/micro_cnn.{c,h}` and `c/model_data.h` into your firmware,
feed an int8 image to `micro_cnn_predict()`, and read back the class. That's it.

---

<div align="center">
<sub>Built by <a href="https://kncn23.github.io">Ata Kaan Can Olcay</a> · MIT licensed</sub>
</div>
