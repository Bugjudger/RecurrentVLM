"""Evaluate RecurrentVLM (or the baseline) with a direct answer, as in Tab. 1 of the paper.

  python evaluate.py --ckpt checkpoints/recurrentvlm --data $DATA --sets vet_cup,vet_card,met,cup16,shell50
  python evaluate.py --ckpt checkpoints/baseline --no_recurrence --data $DATA --sets vet_cup,met

Sets: vet_cup / vet_card (VET-Bench, 50 each), met (MET-Bench, 500), cup16 (Cup x16), shell30 / shell50 / shell100.
The video is read at 8 fps and fed one frame group at a time; each attention layer keeps a recurrent KV cache.
VET-Bench: the option letter with the highest logit. MET-Bench: greedy decoding, scored by the official parser.
"""
import argparse
import json
import os
import re
import time

import torch

import data as D
import model as RM

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='checkpoints/recurrentvlm')
p.add_argument('--data', required=True)
p.add_argument('--sets', default='vet_cup,vet_card,met,cup16,shell50')
p.add_argument('--no_recurrence', action='store_true', help='plain attention (the baseline checkpoint)')
p.add_argument('--n', type=int, default=0, help='only the first n questions of each set (0 = all)')
p.add_argument('--shard', default='0/1', help='i/k: evaluate every k-th question starting at i (one process per GPU)')
p.add_argument('--out', default='results')
a = p.parse_args()

proc, model = RM.load(a.ckpt, recurrent=not a.no_recurrence)
tk = D.Tokens(proc)
backbone = RM.language_backbone(model)


class Stream:
    """Incremental forward with a cache (attention K/V, recurrent for finished frame groups, and GDN states)."""
    def __init__(self):
        self.cache, self.L, self.pos = None, 0, 0

    @torch.inference_mode()
    def feed(self, ids, pix=None, grid=None):
        ids = torch.as_tensor(ids, device=model.device).view(1, -1)
        mm = (ids == tk.VID).int() * 2
        grid = grid.to(model.device) if grid is not None else None
        pid = D.positions(backbone, ids[0], mm[0], grid, self.L, self.pos)
        kw = dict(pixel_values_videos=pix.to(model.device), video_grid_thw=grid) if pix is not None else {}
        out = model(input_ids=ids, mm_token_type_ids=mm, position_ids=pid, past_key_values=self.cache, use_cache=True,
                    logits_to_keep=1, **kw)
        self.cache, self.L, self.pos = out.past_key_values, self.L + ids.shape[1], int(pid[1:].max()) + 1
        return out.logits[0, -1].float()


def met_parse(text, maximum=3):
    """MET-Bench official scoring._parse_choice_answer: the first line after the last 'FINAL ANSWER:' must be 1-3."""
    t = str(text).strip()
    mk = list(re.finditer(r"final\s+answer\s*:\s*", t, re.IGNORECASE))
    if mk:
        t = t[mk[-1].end():].strip()
        t = t.splitlines()[0] if t else ''
    t = re.sub(r"[`*{}\[\]]", "", t.replace(r"\boxed", "")).strip()
    m = re.fullmatch(r"(?:(?:choice|candidate|shell)\s*#?\s*)?([1-" + str(maximum) + r"])[.!]?", t, re.IGNORECASE)
    return m.group(1) if m else None


def answer(item):
    frames, times = D.read_video(item['path'], fps=8)
    groups = D.frame_groups(frames, times)
    pix, grid = tk.pixels(groups)
    n_vis = int(grid[0, 1] * grid[0, 2] // 4)
    st = Stream()
    for g, piece in enumerate(tk.group_pieces(groups, n_vis, item.get('pre'))):
        start = int(grid[:g].prod(-1).sum()) if g else 0
        st.feed(piece, pix[start:start + int(grid[g].prod())], grid[g:g + 1])
    if item['kind'] == 'letter':                         # three options: the letter with the highest logit
        lg = st.feed(tk.tail(item['question'] + D.ASK))
        return 'ABC'[int(lg[tk.LETTERS[:3]].argmax())]
    lg, toks = st.feed(tk.tail(item['question'])), []
    for _ in range(16):                                  # MET-Bench: 'FINAL ANSWER: k', greedy
        nxt = int(lg.argmax())
        if nxt in (tk.IM_END, tk.EOS):
            break
        toks.append(nxt)
        lg = st.feed([nxt])
    return met_parse(tk.tok.decode(toks))


os.makedirs(a.out, exist_ok=True)
i0, k = (int(x) for x in a.shard.split('/'))
tag = os.path.basename(os.path.normpath(a.ckpt))
for name in a.sets.split(','):
    items = D.test_items(name, a.data)
    items = (items[:a.n] if a.n else items)[i0::k]
    t0, rows = time.time(), []
    for it in items:
        pred = answer(it)
        rows.append(dict(video=os.path.basename(it['path']), answer=it['answer'], pred=pred, ok=pred == it['answer']))
    acc = 100 * sum(r['ok'] for r in rows) / max(1, len(rows))
    print(f'{name}: {acc:.1f}% ({sum(r["ok"] for r in rows)}/{len(rows)}), {time.time() - t0:.0f} s', flush=True)
    json.dump(dict(set=name, ckpt=a.ckpt, accuracy=acc, rows=rows),
              open(os.path.join(a.out, f'{tag}_{name}_{i0}of{k}.json'), 'w'), indent=1)
