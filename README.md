# RecurrentVLM

Code and weights for **Recurrent Vision Language Models Solve the Shell Game**.
Weights: [huggingface.co/Bugjudger/RecurrentVLM](https://huggingface.co/Bugjudger/RecurrentVLM).

RecurrentVLM is Qwen3.5-4B with one change: in each of its 8 attention layers, the keys and values of a finished frame
group are recomputed from the layer's own output, so every attention layer carries a state forward once per frame group.
Trained with LoRA on VET-Bench and MET-Bench, it answers with a single token and keeps working on games far longer than
in training.

| | VET-Bench cup | VET-Bench card | MET-Bench | Cup×16 | Shell×50 |
|---|---|---|---|---|---|
| Qwen3.5-4B, fine-tuned (baseline) | 100 | 100 | 91.6 | 37.0 | 38.0 |
| **RecurrentVLM** | **100** | **100** | **99.6** | **91.0** | **99.0** |

Accuracy (%), Tab. 1 of the paper; both rows are the checkpoints in `checkpoints/`.

## install

```sh
pip install -r requirements.txt
```

The base model `Qwen/Qwen3.5-4B` is downloaded from Hugging Face on first use. `flash-linear-attention` provides the
kernels of the 24 Gated DeltaNet layers. All runs used one RTX A5000 (24 GB) per process.

## data

Everything goes into one folder, `$DATA`:

```
$DATA/
  vetbench/{cup,card}/        VET-Bench test set (QA.json + 50 videos each)
  vetbench_long/cup16/        Cup×16: 100 cup videos with 16 swaps (test only)
  vetbench_train/{cup,card}/  training videos with 1-8 swaps
  met_bench/                  met_train.npz, qa.json, videos/ (MET-Bench, Shell×30/50/100)
```

VET-Bench test set:

```sh
hf download tiedong/vetbench --repo-type dataset --local-dir $DATA/vetbench
```

VET-Bench training videos and Cup×16 come from the official VET-Bench generator. Put `cup.html` and `card.html` of
[liutiedong/shellgame](https://github.com/liutiedong/shellgame) (commit 985ab6b) into `vet_generator/`, then export
(headless Chromium, CPU only; every batch is seeded). We used 300-355 cup and 150-175 card videos per number of swaps:

```sh
for S in 1 2 3 4 5 6 7 8; do
  python data/gen_vet_videos.py --generator_dir vet_generator --split train --task cup  --swaps $S --n 330 --out $DATA/vetbench_train
  python data/gen_vet_videos.py --generator_dir vet_generator --split train --task card --swaps $S --n 165 --out $DATA/vetbench_train
done
python data/gen_vet_videos.py --generator_dir vet_generator --split long --task cup --swaps 16 --n 100 --batch 5 --out $DATA/vetbench_long/cup16
```

MET-Bench Shell: download the parquet files, then build the training arrays and the test videos
(one swap image = one frame group of two identical frames, 8 fps):

```sh
hf download vanyacohen/MET-Bench-Shell --repo-type dataset --local-dir $DATA/met_bench_shell/hf
python data/build_met.py --parquet_dir $DATA/met_bench_shell/hf --out $DATA/met_bench
```

## pretrained weights

```sh
hf download Bugjudger/RecurrentVLM --local-dir checkpoints
```

| folder | model | steps |
|---|---|---|
| `checkpoints/recurrentvlm` | RecurrentVLM, Tab. 1 | 2,500 |
| `checkpoints/baseline` | Qwen3.5-4B fine-tuned on the same data without recurrence | 5,000 |

Each folder is a LoRA adapter (rank 16, 130 MB) on `Qwen/Qwen3.5-4B`. To use it in your own code:

```python
import model
proc, net = model.load('checkpoints/recurrentvlm')                         # RecurrentVLM
proc, net = model.load('checkpoints/baseline', recurrent=False)            # the baseline
```

## evaluate

```sh
python evaluate.py --ckpt checkpoints/recurrentvlm --data $DATA --sets vet_cup,vet_card,met,cup16,shell50
python evaluate.py --ckpt checkpoints/baseline --no_recurrence --data $DATA --sets vet_cup,vet_card,met,cup16,shell50
```

This prints the accuracy of each set and writes every answer to `results/`. To split a run over 4 GPUs, start
4 processes with `--shard 0/4` ... `--shard 3/4`. Other sets: `shell30`, `shell100`.

With `checkpoints/recurrentvlm`, this code gives exactly the numbers of the paper: vet_cup 100.0 (50/50),
vet_card 100.0 (50/50), met 99.6 (498/500), cup16 91.0 (91/100), shell50 99.0 (99/100); about 15 minutes on 4 RTX A5000.

## train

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

## how it works

`model.py` is the whole method (175 lines):

- `segments` cuts the token sequence after every `<|vision_end|>`; each segment is one frame group with the text before
  it (the instruction, timestamps, the MET-Bench rules). The question and the answer form a last, open segment.
- `_serial` runs an attention layer segment by segment. A query of segment t attends to the recurrent keys and values of
  segments < t and to the ordinary keys and values of its own segment; after segment t ends, `recurrent_kv` recomputes
  its keys and values from the layer output (input norm, K/V projections, key norm, rotary positions of the same layer).
- At inference, `evaluate.py` feeds one frame group at a time; the same layer runs as usual and its cached keys and values
  are overwritten with the recurrent ones, which gives the same result as `_serial` on the whole video.
- `install(model, recurrent=False)` keeps plain attention: the baseline uses exactly the same code and data.

## files

```
model.py              recurrent KV cache, loading
data.py               frames, prompts, token layout, frame-wise labels, training and test sets
train.py              training (torchrun)
evaluate.py           evaluation
data/gen_vet_videos.py   VET-Bench generator -> training videos, Cup×16
data/build_met.py        MET-Bench parquet -> training arrays, test videos
checkpoints/          RecurrentVLM and baseline LoRA weights (downloaded from Hugging Face)
```

## citation

```bibtex
@article{ye2026recurrentvlm,
  title   = {Recurrent Vision Language Models Solve the Shell Game},
  author  = {Ye, Dingqiang and Xu, Jiacong and Zhang, Wen and Mei, Yiqun and Patel, Vishal M.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## license

MIT, see `LICENSE`. VET-Bench and MET-Bench keep their own licenses.
