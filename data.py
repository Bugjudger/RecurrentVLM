"""Data: frame reading, prompts, the token layout of a video, frame-wise labels, and the two training sources
(VET-Bench generator videos and the MET-Bench training split)."""
import glob
import json
import os

import cv2
import numpy as np
import torch

# ----------------------------------------------------------------------------------------------- prompts
INSTR = ('Streaming video. Frames arrive one at a time in time order. Questions about the current state of the scene '
         'may be asked at any time; answer from what has happened so far.')
THINK = '<think>\n\n</think>\n\n'                       # direct answer, empty thinking block
ASK = '\nAnswer with the option letter.'
VET_Q = {'cup': 'Which cup contains the ball at the end of the video?',
         'card': 'Where is the Queen of Hearts at the end of the video?'}
OPTS = ['Left', 'Middle', 'Right']
# MET-Bench Shell, official zero-shot prompt (one image per swap)
MET_DOMAIN = ("The shell game is a classic game where a ball is hidden under one of three shells. You are a helpful assistant "
              "that tracks the position of the ball during the swaps and determines the final position of the ball. We label "
              "the shells 1, 2, 3. The ball starts under one of the numbered shells which we call the initial state, and each "
              "move is shell swap of shell x and y written 'x swap y'.\n")
MET_FINAL = ("Now what is the final position of the ball? Only output the final ball location as a single number 1, 2, or 3. "
             "If there are no moves you must still just predict the location. Start the next message with FINAL ANSWER:")
MET_MOVES = ("Here are the moves played: the video shows the moves in order, one image per move. "
             "The shells with the numbers highlighted green are being swapped.")


def met_pre(init):
    """Text shown before the first swap image: rules, question, initial shell."""
    return MET_DOMAIN + '\n' + MET_FINAL + '\n' + f'The initial state is: {init}\n' + MET_MOVES


# ----------------------------------------------------------------------------------------------- frames
SIZES = [(192, 256), (160, 288), (224, 224)]             # (H, W) buckets; VET 480x640 -> 192x256, MET 400x400 -> 224x224


def frame_size(h, w):
    a = np.log(w / h)
    return min(SIZES, key=lambda s: abs(np.log(s[1] / s[0]) - a))


def resize(fr, size):
    h, w = size
    return fr if fr.shape[:2] == (h, w) else cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)


def read_video(path, fps=8):
    """Frames at `fps` (Qwen's frame sampling: n = T / video_fps * fps, evenly spaced), an even number of them.
    -> frames [N, H, W, 3] uint8 RGB, times [N] in seconds"""
    cap = cv2.VideoCapture(path)
    T, vfps = int(cap.get(7)), cap.get(5) or 30.
    W, H = int(cap.get(3)), int(cap.get(4))
    n = min(max(int(T / vfps * fps), 4), 768, T)
    idx = np.linspace(0, T - 1, n).round().astype(int).tolist()
    size, want, got = frame_size(H, W), set(idx), {}
    for i in range(max(idx) + 1):
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                got[i] = resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), size)
    cap.release()
    keep = [i for i in idx if i in got]
    frames, times = np.stack([got[i] for i in keep]), [i / vfps for i in keep]
    if len(frames) % 2:                                  # a frame group = 2 consecutive frames (one temporal patch)
        frames, times = frames[1:], times[1:]
    return frames, list(times)


# ----------------------------------------------------------------------------------------------- token layout
class Tokens:
    def __init__(self, proc):
        self.proc, self.tok = proc, proc.tokenizer
        t = self.tok
        self.IM_END = t.convert_tokens_to_ids('<|im_end|>')
        self.EOS = t.convert_tokens_to_ids('<|endoftext|>')
        self.VS, self.VE = t.convert_tokens_to_ids('<|vision_start|>'), t.convert_tokens_to_ids('<|vision_end|>')
        self.VID = t.convert_tokens_to_ids('<|video_pad|>')
        self.LETTERS = [t.encode(c, add_special_tokens=False)[0] for c in 'ABCDEFGH']
        self.DIGITS = t.convert_tokens_to_ids(['1', '2', '3'])

    def text(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def pixels(self, groups):
        o = self.proc.video_processor(videos=[g for g, _ in groups], do_resize=False, do_sample_frames=False,
                                      cap_pixels_per_frame=True, return_tensors='pt')
        return o['pixel_values_videos'], o['video_grid_thw']

    def group_pieces(self, groups, n_vis, pre=None):
        """One token list per frame group, each ending with <|vision_end|>: every group is its own user turn
        '<t seconds><|vision_start|> video tokens <|vision_end|>'; the instruction (and `pre`) come first."""
        out = []
        for g, (_, t) in enumerate(groups):
            if g == 0:
                head = '<|im_start|>user\n' + INSTR + '<|im_end|>\n'
                if pre:
                    head += '<|im_start|>user\n' + pre + '<|im_end|>\n'
            else:
                head = '<|im_end|>\n'
            out.append(self.text(head) + self.text('<|im_start|>user\n' + f'<{t:.1f} seconds>') +
                       [self.VS] + [self.VID] * n_vis + [self.VE])
        return out

    def tail(self, question):
        return self.text('<|im_end|>\n') + self.text('<|im_start|>user\n' + question + '<|im_end|>\n<|im_start|>assistant\n' + THINK)


def frame_groups(frames, times):
    return [(frames[k:k + 2], (times[k] + times[k + 1]) / 2) for k in range(0, len(frames) - 1, 2)]


def build(tk, frames, times, question, answer_ids, labels=None, pre=None):
    """Training sequence -> dict(ids, mm, pix, grid, ans_pos (positions of the answer tokens), group_end
    (position of every <|vision_end|>), labels (ball position after every frame group, -1 = no label))."""
    groups = frame_groups(frames, times)
    pix, grid = tk.pixels(groups)
    n_vis = int(grid[0, 1] * grid[0, 2] // 4)
    ids, ends = [], []
    for p in tk.group_pieces(groups, n_vis, pre):
        ids.extend(p)
        ends.append(len(ids) - 1)
    ids.extend(tk.tail(question))
    ans_pos = list(range(len(ids), len(ids) + len(answer_ids)))
    ids.extend(answer_ids)
    end_pos = len(ids)                                    # <|im_end|> after the answer is supervised too
    ids.append(tk.IM_END)
    ids = torch.tensor(ids)
    return dict(ids=ids, mm=(ids == tk.VID).int() * 2, pix=pix, grid=grid, ans_pos=torch.tensor(ans_pos),
                ans_ids=torch.tensor(answer_ids), end_pos=end_pos, group_end=torch.tensor(ends),
                labels=None if labels is None else torch.as_tensor(np.asarray(labels)[:len(ends)]).long())


def positions(backbone, ids, mm, grid, text_offset=0, pos_offset=0):
    """position_ids [4, 1, L]: text positions + Qwen3.5's 3-D mRoPE positions."""
    ids2, mm2 = ids.view(1, -1), mm.view(1, -1)
    kw = dict(video_grid_thw=grid) if grid is not None else {}
    pos3, _ = backbone.get_rope_index(ids2, mm_token_type_ids=mm2, **kw)
    pos3 = pos3 + pos_offset
    tp = torch.arange(text_offset, text_offset + ids2.shape[1], device=ids2.device).view(1, 1, -1)
    return torch.cat([tp, pos3], 0)


# ----------------------------------------------------------------------------------------------- training sources
class VETTrain:
    """Videos exported from the official VET-Bench generator (data/gen_vet_videos.py --split train): 1-8 swaps."""
    HIDE_MS = {'cup': 1900, 'card': 1300}                 # the ball is covered / the queen is turned face down

    def __init__(self, root):
        self.pool = {}
        for f in sorted(glob.glob(os.path.join(root, '*', 'part_*.json'))):
            for r in json.load(open(f)):
                r['video'] = os.path.join(os.path.dirname(f), 'videos', os.path.basename(r['video']))
                self.pool.setdefault((r['task'], int(r['swaps_n'])), []).append(r)

    @staticmethod
    def labels(r, times):
        """Ball position (0 = left) at the second frame of each group, from the generator's timeline; -1 while the
        ball's cup is between 20% and 80% of a swap."""
        out, pos, sw = [], r['pos'], r['swaps']
        for t in times[1::2]:
            ms = 1000.0 * t
            if ms < r['shuffle_start']:
                out.append(pos[0] - 1)
                continue
            k, tic = divmod(ms - r['shuffle_start'], r['cycle'])
            k = int(k)
            if k >= len(sw):
                out.append(pos[-1] - 1)
            elif tic >= r['dur']:
                out.append(pos[k + 1] - 1)
            elif pos[k] not in sw[k]:
                out.append(pos[k] - 1)
            else:
                e = 0.5 - 0.5 * np.cos(np.pi * tic / r['dur'])
                out.append(pos[k] - 1 if e < 0.2 else pos[k + 1] - 1 if e > 0.8 else -1)
        return np.asarray(out, int)

    def sample(self, rng, task, max_swaps=8, p_shuffle=0.5):
        if task == 'cup':
            rng.integers(1)                               # (kept: the original draws the number of cups here)
        have = sorted(S for (t, S) in self.pool if t == task and S <= max_swaps)
        want = int(rng.integers(1, max_swaps + 1))
        S = want if want in have else max([s for s in have if s <= want] or [have[0]])
        rows = self.pool[(task, S)]
        r = rows[int(rng.integers(len(rows)))]
        frames, times = read_video(r['video'], fps=8)
        labels = self.labels(r, times)
        if any(labels[g] >= 0 and 1000 * times[2 * g] >= self.HIDE_MS[task] for g in range(len(labels))):
            rng.random()                                  # (kept: the original draws its mid-video question option here)
        final = r['pos'][-1] - 1
        perm = rng.permutation(3) if rng.random() < p_shuffle else np.arange(3)
        if task == 'cup':
            rng.random()                                  # (kept: one draw of the original option wording)
        q = VET_Q[task] + '\n' + '\n'.join(f'({"ABC"[i]}) {OPTS[j]}' for i, j in enumerate(perm)) + ASK
        return dict(frames=frames, times=times, labels=labels, question=q, answer='ABC'[list(perm).index(final)],
                    kind='letter', n_swaps=S)


class METTrain:
    """MET-Bench Shell training split (data/build_met.py -> met_train.npz): 50,000 games of 100 swaps. A training game
    is a run of 1-30 consecutive swaps; runs that match a test game are skipped. One image per swap = one frame group."""

    def __init__(self, npz):
        z = np.load(npz)
        self.A, self.S = z['A'], z['S']
        self.img = {}
        for k in (12, 13, 23):
            x = cv2.cvtColor(cv2.imdecode(z[f'img{k}'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            self.img[k] = resize(x, frame_size(*x.shape[:2]))
        self.test = set(str(k) for k in z['test_keys'])

    def sample(self, rng, n_swaps):
        N, T = self.A.shape
        L = n_swaps
        for _ in range(50):
            i, t0 = int(rng.integers(N)), int(rng.integers(0, T - L + 1))
            acts, st = self.A[i, t0:t0 + L], self.S[i, t0:t0 + L + 1].astype(int)
            if '%d:%d:' % (L, st[0]) + ','.join(str(int(a)) for a in acts) not in self.test:
                break
        else:
            raise RuntimeError('MET: 50 collisions with test games')
        frames = np.stack([self.img[int(a)] for a in acts for _ in range(2)])
        if L > 1:
            rng.random()                                  # (kept: one draw of the original mid-video question option)
        return dict(frames=frames, times=(np.arange(len(frames)) / 8.0).tolist(), labels=st[1:] - 1, question=MET_FINAL,
                    answer=f'FINAL ANSWER: {st[-1]}', kind='text', pre=met_pre(int(st[0])), n_swaps=L)


# ----------------------------------------------------------------------------------------------- test sets
def test_items(name, root):
    """-> list of dict(path, question, answer, kind ('letter' | 'met'), pre). root = the folder made by data/*.py."""
    if name in ('vet_cup', 'vet_card') or name.startswith('cup'):
        base = os.path.join(root, 'vetbench', name[4:]) if name.startswith('vet_') else os.path.join(root, 'vetbench_long', name)
        vdir = base if name.startswith('vet_') else os.path.join(base, 'videos')
        return [dict(path=os.path.join(vdir, q['video']), question=q['question'].split('\nOutput your final answer')[0],
                     answer=q['answer'], kind='letter') for q in json.load(open(os.path.join(base, 'QA.json')))]
    if name == 'met' or name.startswith('shell'):         # met = MET-Bench (500 games of 10 swaps); shell50 = Shell x50
        qa = json.load(open(os.path.join(root, 'met_bench', 'qa.json')))[name]
        return [dict(path=os.path.join(root, 'met_bench', d['video']), question=MET_FINAL, answer=str(d['final_state']),
                     kind='met', pre=met_pre(d['initial_state'])) for d in qa]
    raise ValueError(name)
