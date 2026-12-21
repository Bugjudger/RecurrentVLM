# RecurrentVLM: Recurrent Vision Language Models Solve the Shell Game

[Dingqiang Ye](https://bugjudger.github.io/), [Jiacong Xu](https://www.jiacongxu.net/), [Wen Zhang](https://kkwenz.github.io/), [Yiqun Mei](https://yiqunmei.net/), [Vishal M. Patel](https://engineering.jhu.edu/faculty/vishal-patel/)

**Official Implementation**

[Paper](https://arxiv.org/abs/2611.25210) | [Checkpoint](https://huggingface.co/Bugjudger/RecurrentVLM)

## Overview

RecurrentVLM turns every attention layer of a vision language model into a recurrence over time by changing what the
KV cache stores, and follows the ball through shell games far longer than any it was trained on.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Current VLMs lose the ball in long shell games; RecurrentVLM stays correct at every swap with one token.">
</p>

**Try it yourself.** The ball goes under a cup, and the cups are swapped 4 times. Where is the ball at the end?

<p align="center">
  <img src="assets/game.gif" width="400" alt="A shell game with three cups and four swaps.">
</p>

<details>
<summary>Answer</summary>

The middle cup. You followed the cup with your eyes, one swap at a time, and never looked back at the first frame.
That is a recurrence: the new position comes from the last position and the current swap. A standard VLM has no such
state, so it drifts when the game gets long. RecurrentVLM adds it.

</details>

## Results

Accuracy (%). Both models are Qwen3.5-4B fine-tuned on the same videos with the same losses; the only difference is
the recurrent KV cache. Training games have at most 8 cup swaps and 30 shell swaps, so the last two columns are
longer than anything seen in training.

| | VET-Bench cup | VET-Bench card | MET-Bench | Cup×16 | Shell×50 |
|---|---|---|---|---|---|
| swaps per game | 5 | 5 | 10 | **16** | **50** |
| Qwen3.5-4B, fine-tuned (baseline) | 100 | 100 | 91.6 | 37.0 | 38.0 |
| **RecurrentVLM** | **100** | **100** | **99.6** | **91.0** | **99.0** |

With three positions, a random guess scores 33%. RecurrentVLM answers with a single token, without thinking.

## How It Works

**One change to the KV cache.** A standard attention layer caches the keys and values of its *inputs*, so a later frame
can only look back at what earlier frames looked like. RecurrentVLM caches the keys and values of the layer's own
*outputs*, once per frame group. A later frame now reads what the layer already concluded about earlier frames, for
example where the ball was after the last swap, and updates it.

<p align="center">
  <img src="assets/method.png" width="100%" alt="Standard KV cache versus recurrent KV cache.">
</p>

- **No new parameters.** The same norm, the same K/V projections, and the same rotary positions are reused. Each of the
  8 attention layers of Qwen3.5-4B carries a state forward; the other layers are untouched.
- **Same memory.** The cache has the same size as before; only its content changes. Answering a 12-second video takes
  1.2 s instead of 1.0 s.
- **175 lines.** `model.py` is the whole method.

**Frame-wise supervision.** The final answer alone gives one training signal per video. During training, we also ask
the model to name the ball's position after every frame group. At test time it only outputs the answer.

<p align="center">
  <img src="assets/fws.png" width="62%" alt="Frame-wise supervision: the output after each frame group names the ball's position.">
</p>

**The aha moment.** Training does not improve smoothly. Between steps 1,200 and 1,500 the loss suddenly drops, and from
then on the model also solves 50-swap games, although it never trained on more than 30 swaps. The baseline does not
get there within 5,000 steps.

<p align="center">
  <img src="assets/aha.png" width="70%" alt="Training loss, training accuracy, and length generalization of the baseline and RecurrentVLM.">
</p>

## Installation

```sh
git clone https://github.com/Bugjudger/RecurrentVLM.git
cd RecurrentVLM
pip install -r requirements.txt
```

The base model `Qwen/Qwen3.5-4B` is downloaded from Hugging Face on first use. `flash-linear-attention` provides the
kernels of the 24 Gated DeltaNet layers. All runs used one RTX A5000 (24 GB) per process.

## Checkpoint

```sh
hf download Bugjudger/RecurrentVLM --local-dir checkpoints
```

| folder | model | steps |
|---|---|---|
| `checkpoints/recurrentvlm` | RecurrentVLM | 2,500 |
| `checkpoints/baseline` | Qwen3.5-4B fine-tuned on the same data without recurrence | 5,000 |

Each folder is a LoRA adapter (rank 16, 130 MB) on `Qwen/Qwen3.5-4B`. To use it in your own code:

```python
import model
proc, net = model.load('checkpoints/recurrentvlm')                         # RecurrentVLM
proc, net = model.load('checkpoints/baseline', recurrent=False)            # the baseline
```

## Data

Everything goes into one folder, `$DATA`:

```
$DATA/
  vetbench/{cup,card}/        VET-Bench test set (QA.json + 50 videos each)
  vetbench_long/cup16/        Cup×16: 100 cup videos with 16 swaps (test only)
  vetbench_train/{cup,card}/  training videos with 1-8 swaps
  met_bench/                  met_train.npz, qa.json, videos/ (MET-Bench, Shell×30/50/100)
```

**VET-Bench test set.**

```sh
hf download tiedong/vetbench --repo-type dataset --local-dir $DATA/vetbench
```

**MET-Bench.** Download the parquet files, then build the training arrays and the test videos
(one swap image = one frame group of two identical frames, 8 fps):

```sh
hf download vanyacohen/MET-Bench-Shell --repo-type dataset --local-dir $DATA/met_bench_shell/hf
python data/build_met.py --parquet_dir $DATA/met_bench_shell/hf --out $DATA/met_bench
```

**VET-Bench training videos and Cup×16.** Both come from the official VET-Bench generator. Put `cup.html` and
`card.html` of [liutiedong/shellgame](https://github.com/liutiedong/shellgame) (commit 985ab6b) into `vet_generator/`,
then export (headless Chromium, CPU only). The batches and their seeds are fixed in the script, so this exports the
same games as ours: 2,680 cup and 1,320 card training videos, and the 100 Cup×16 videos. The 17 runs can go in parallel:

```sh
for S in 1 2 3 4 5 6 7 8; do
  python data/gen_vet_videos.py --generator_dir vet_generator --split train --task cup  --swaps $S --out $DATA/vetbench_train
  python data/gen_vet_videos.py --generator_dir vet_generator --split train --task card --swaps $S --out $DATA/vetbench_train
done
python data/gen_vet_videos.py --generator_dir vet_generator --split long --out $DATA/vetbench_long/cup16
```

## Evaluation

```sh
python evaluate.py --ckpt checkpoints/recurrentvlm --data $DATA --sets vet_cup,vet_card,met,cup16,shell50
python evaluate.py --ckpt checkpoints/baseline --no_recurrence --data $DATA --sets vet_cup,vet_card,met,cup16,shell50
```

This prints the accuracy of each set and writes every answer to `results/`. To split a run over 4 GPUs, start
4 processes with `--shard 0/4` ... `--shard 3/4`. Other sets: `shell30`, `shell100`.

With `checkpoints/recurrentvlm`, this code gives exactly the numbers of the paper: vet_cup 100.0 (50/50),
vet_card 100.0 (50/50), met 99.6 (498/500), cup16 91.0 (91/100), shell50 99.0 (99/100); about 15 minutes on 4 RTX A5000.

## Training

```sh
torchrun --nproc_per_node 4 train.py --data $DATA --out out/recurrentvlm
torchrun --nproc_per_node 4 train.py --data $DATA --out out/baseline --no_recurrence --steps 5000
```

The defaults are the recipe of the paper:

| setting | value |
|---|---|
| data | VET-Bench cups 0.35, cards 0.15 (1-8 swaps), MET-Bench 0.5 (1-30 swaps), no curriculum |
| loss | final answer + frame-wise supervision (the output at every `<|vision_end|>` names the ball's position, 1/2/3) + `<|im_end|>` after the answer, weights 1 |
| LoRA | rank 16, alpha 32, all linear layers of the language model; vision encoder frozen |
| optimizer | AdamW, betas (0.9, 0.95), no weight decay, lr 1e-4, 30 warmup steps, cosine decay to 10% |
| batch | 4 videos per step, one per GPU; gradients clipped at 1.0; bf16; gradient checkpointing |
| steps | 2,500 for RecurrentVLM (6.3 s/step on 4 RTX A5000), 5,000 for the baseline (2.5 s/step) |
| recurrence | gradients flow back through the recurrent KV cache of the last 8 frame groups (sliding, per frame group); GDN layers are not truncated |

## Code

```
model.py              recurrent KV cache, loading
data.py               frames, prompts, token layout, frame-wise labels, training and test sets
train.py              training (torchrun)
evaluate.py           evaluation
data/gen_vet_videos.py   VET-Bench generator -> training videos, Cup×16
data/build_met.py        MET-Bench parquet -> training arrays, test videos
checkpoints/          RecurrentVLM and baseline LoRA weights (downloaded from Hugging Face)
```

`model.py` in three steps:

- `segments` cuts the token sequence after every `<|vision_end|>`; each segment is one frame group with the text before
  it (the instruction, timestamps, the MET-Bench rules). The question and the answer form a last, open segment.
- `_serial` runs an attention layer segment by segment. A query of segment t attends to the recurrent keys and values of
  segments < t and to the ordinary keys and values of its own segment; after segment t ends, `recurrent_kv` recomputes
  its keys and values from the layer output (input norm, K/V projections, key norm, rotary positions of the same layer).
- At inference, `evaluate.py` feeds one frame group at a time; the same layer runs as usual and its cached keys and values
  are overwritten with the recurrent ones, which gives the same result as `_serial` on the whole video.

`install(model, recurrent=False)` keeps plain attention: the baseline uses exactly the same code and data.

## Citation

```bibtex
@article{ye2026recurrentvlm,
  title   = {Recurrent Vision Language Models Solve the Shell Game},
  author  = {Ye, Dingqiang and Xu, Jiacong and Zhang, Wen and Mei, Yiqun and Patel, Vishal M.},
  journal = {arXiv preprint arXiv:2611.25210},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B), and the recurrent KV cache is inspired by the
[Recurrent Transformer](https://arxiv.org/abs/2604.21215). The games come from [VET-Bench](https://vetbench.github.io)
and [MET-Bench](https://huggingface.co/datasets/vanyacohen/MET-Bench-Shell). The code layout follows
[nanoGPT](https://github.com/karpathy/nanoGPT).

## License

MIT, see `LICENSE`. VET-Bench and MET-Bench keep their own licenses.
