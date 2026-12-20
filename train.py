"""Train RecurrentVLM (paper Sec. 3-4.1): Qwen3.5-4B + LoRA, recurrent KV cache in the 8 attention layers,
final answer + frame-wise supervision, on VET-Bench generator videos and the MET-Bench training split.

  torchrun --nproc_per_node 4 train.py --data $DATA --out out/recurrentvlm                                # 2,500 steps
  torchrun --nproc_per_node 4 train.py --data $DATA --out out/baseline --no_recurrence --steps 5000        # the baseline

One step = 4 videos (one per GPU). Defaults are the paper recipe; no curriculum, no masking.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import model as RM

p = argparse.ArgumentParser()
p.add_argument('--data', required=True, help='folder prepared by data/*.py (vetbench_train/, met_bench/met_train.npz)')
p.add_argument('--out', required=True)
p.add_argument('--no_recurrence', action='store_true', help='train the baseline: same data and losses, plain attention')
p.add_argument('--steps', type=int, default=2500)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--warmup', type=int, default=30)
p.add_argument('--lora_rank', type=int, default=16)
p.add_argument('--trunc', type=int, default=8, help='frame groups that gradients flow back through the recurrent KV cache')
p.add_argument('--mix', default='vet_cup:0.35,vet_card:0.15,met:0.5')
p.add_argument('--max_vet_swaps', type=int, default=8)
p.add_argument('--max_met_swaps', type=int, default=30)
p.add_argument('--frame_loss', type=float, default=1.0, help='weight of frame-wise supervision')
p.add_argument('--batch', type=int, default=1, help='videos per GPU per step')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--save_every', type=int, default=500)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--stop_after', type=int, default=0, help='stop after this many steps (quick checks); 0 = all')
args = p.parse_args()

DDP = 'RANK' in os.environ
if DDP:
    import torch.distributed as dist
    dist.init_process_group('nccl')
    RANK, WORLD, LOCAL = dist.get_rank(), dist.get_world_size(), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(LOCAL)
else:
    RANK, WORLD, LOCAL = 0, 1, 0
dev = f'cuda:{LOCAL}'
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
MIX = [(k.split(':')[0], float(k.split(':')[1])) for k in args.mix.split(',')]


class Videos(torch.utils.data.Dataset):
    """Sample i is drawn from np.random.default_rng([seed, i, attempt]), so the data order is fixed by the seed."""
    vet = met = None

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, i):
        if Videos.vet is None:
            Videos.vet = D.VETTrain(os.path.join(args.data, 'vetbench_train'))
            Videos.met = D.METTrain(os.path.join(args.data, 'met_bench', 'met_train.npz'))
        for attempt in range(20):
            rng = np.random.default_rng([args.seed, i, attempt])
            try:
                kind = MIX[int(rng.choice(len(MIX), p=np.array([w for _, w in MIX]) / sum(w for _, w in MIX)))][0]
                rng.random()                              # (kept: the original draws a masking option here; unused)
                if kind == 'met':
                    return Videos.met.sample(rng, int(rng.integers(1, args.max_met_swaps + 1)))
                return Videos.vet.sample(rng, kind[4:], args.max_vet_swaps)
            except Exception as e:                       # e.g. an unreadable video: draw again
                print('sample error', i, attempt, repr(e)[:200], flush=True)
        raise RuntimeError(f'sample {i}: 20 failures')


class Order(torch.utils.data.Sampler):
    def __iter__(self):
        for s in range(args.steps):
            for j in range(args.batch):
                yield (s * WORLD + RANK) * args.batch + j

    def __len__(self):
        return args.steps * args.batch


proc, model = RM.load(recurrent=not args.no_recurrence, device=dev, for_training=True, lora_rank=args.lora_rank)
RM.STATE.trunc = args.trunc
tk = D.Tokens(proc)
lm = model.base_model.model                              # Qwen3_5ForConditionalGeneration (LoRA inside)
backbone = RM.language_backbone(lm)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.train()
params = [q for q in model.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
DIGITS = torch.tensor(tk.DIGITS, device=dev)            # frame-wise answers '1', '2', '3' (left, middle, right)
if DDP:
    for q in params:
        dist.broadcast(q.data, 0)


def answer_ids(s):
    return [tk.LETTERS['ABC'.index(s['answer'])]] if s['kind'] == 'letter' else tk.text(s['answer'])


def video_loss(s):
    """Eq. 3: -log p(answer) - sum_t log p(s_t), plus <|im_end|> after the answer."""
    b = D.build(tk, s['frames'], s['times'], s['question'], answer_ids(s), s['labels'], s.get('pre'))
    ids, mm, grid = b['ids'].to(dev), b['mm'].to(dev), b['grid'].to(dev)
    pid = D.positions(backbone, ids, mm, grid)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hs = backbone(input_ids=ids[None], mm_token_type_ids=mm[None], position_ids=pid,
                      pixel_values_videos=b['pix'].to(dev), video_grid_thw=grid, use_cache=False).last_hidden_state[0]
        ans_logits = lm.lm_head(hs[b['ans_pos'].to(dev) - 1]).float()
        end_logits = lm.lm_head(hs[b['end_pos'] - 1:b['end_pos']]).float()
    ce = F.cross_entropy(ans_logits, b['ans_ids'].to(dev))
    loss = ce + F.cross_entropy(end_logits, torch.tensor([tk.IM_END], device=dev))
    st = dict(ce=float(ce), kind=s['kind'], frame_acc=None)
    lab = b['labels'].to(dev)
    keep = lab >= 0                                      # groups in the middle of a VET swap have no label
    if keep.any():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fl = lm.lm_head(hs[b['group_end'].to(dev)[keep]]).float()      # output at every <|vision_end|>
        y = DIGITS[lab[keep]]
        fce = F.cross_entropy(fl, y)
        loss = loss + args.frame_loss * fce
        st.update(frame_ce=float(fce), frame_acc=float((fl.argmax(-1) == y).float().mean()))
    return loss, st


def save(d):
    model.save_pretrained(d)
    json.dump(dict(base_model=RM.BASE_MODEL, recurrent=not args.no_recurrence, trunc=args.trunc, **vars(args)),
              open(os.path.join(d, 'recurrentvlm.json'), 'w'), indent=1)


loader = iter(torch.utils.data.DataLoader(Videos(), batch_size=args.batch, sampler=Order(), collate_fn=lambda x: x,
                                          num_workers=args.workers, prefetch_factor=4, persistent_workers=True))
t0, window = time.time(), []
for step in range(1, args.steps + 1):
    f = min(1., step / args.warmup) * (0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.9 + 0.1)   # cosine to 10%
    for g in opt.param_groups:
        g['lr'] = args.lr * f
    batch = next(loader)
    for s in batch:
        loss, st = video_loss(s)
        (loss / len(batch)).backward()
        window.append(st)
    if DDP:                                              # average gradients over GPUs
        flat = torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten().float() for q in params])
        dist.all_reduce(flat)
        flat /= WORLD
        o = 0
        for q in params:
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            q.grad.copy_(flat[o:o + q.numel()].view_as(q))
            o += q.numel()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
    if math.isfinite(gn):
        opt.step()
    opt.zero_grad(set_to_none=True)
    if (step % 10 == 0 or step <= 3) and RANK == 0:
        mean = lambda k, kind=None: round(float(np.mean([x[k] for x in window if x.get(k) is not None and kind in (None, x['kind'])] or [np.nan])), 4)  # noqa: E731
        rec = dict(step=step, ce_met=mean('ce', 'text'), ce_vet=mean('ce', 'letter'), frame_ce=mean('frame_ce'), frame_acc=mean('frame_acc'),
                   grad_norm=round(gn, 3), lr=opt.param_groups[0]['lr'], sec=round(time.time() - t0))
        print(json.dumps(rec), flush=True)
        open(os.path.join(args.out, 'log.jsonl'), 'a').write(json.dumps(rec) + '\n')
    if step % 10 == 0 or step <= 3:
        window = []
    if RANK == 0 and (step % args.save_every == 0 or step == args.steps):
        save(os.path.join(args.out, f'step{step}'))
    if args.stop_after and step >= args.stop_after:
        break
if DDP:
    dist.destroy_process_group()
