"""Export cup / card videos from the official VET-Bench generator (cup.html / card.html of github.com/liutiedong/shellgame,
commit 985ab6b) in headless Chromium, with the settings of the VET-Bench test set (3 objects, 2 s per swap, 640x480,
30 fps, no scene randomization). Math.random is replaced by a seeded mulberry32, so every video is reproducible.

  --split train : the training videos of one task and one number of swaps (1-8); writes <out>/<task>/videos/*.mp4 and
                  <out>/<task>/part_s<S>_b<batch>.json with the per-swap positions that data.VETTrain turns into
                  frame-wise labels. All 16 runs together: 2,680 cup and 1,320 card videos.
  --split long  : Cup x16, the 100 test videos with 16 swaps; writes <out>/videos/*.mp4 and <out>/QA.json in the
                  VET-Bench QA format.

The batches and their seeds are those of the paper, so the same games are exported. Runs of different tasks / swaps can
go in parallel; a run that is started again skips the batches it already wrote.
  python data/gen_vet_videos.py --generator_dir vet_generator --split train --task cup --swaps 3 --out $DATA/vetbench_train
  python data/gen_vet_videos.py --generator_dir vet_generator --split long --out $DATA/vetbench_long/cup16
Needs: pip install playwright==1.64.0 && playwright install chromium
"""
import argparse
import functools
import http.server
import io
import json
import os
import threading
import time
import zipfile

from playwright.sync_api import sync_playwright

SEEDED_RANDOM = """(() => { let s = %d >>> 0;
  Math.random = function () { s = (s + 0x6D2B79F5) >>> 0; let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();"""
SETUP = """([s, n]) => {
  const sw = document.getElementById('anim-swaps'); sw.max = '1000'; sw.value = String(s);
  sw.dispatchEvent(new Event('input', {bubbles: true}));
  document.getElementById('export-count').value = String(n);
  document.getElementById('export-resolution').value = '640x480';
  document.getElementById('export-fps').value = '30';
  document.getElementById('export-randomize').checked = false;
  const mo = document.getElementById('export-multi-object') || document.getElementById('multi-object');
  if (mo) { mo.checked = false; mo.dispatchEvent(new Event('change', {bubbles: true})); }
  return document.getElementById('anim-swaps-val').textContent; }"""
# timeline of the generator, used for frame-wise labels: ball hidden / queen face down at shuffle_start, then one swap per cycle
TIMING = {'cup': dict(shuffle_start=1900, cycle=2000, dur=2000), 'card': dict(shuffle_start=1300, cycle=2050, dur=2000)}
# Batches of the paper, one seed per batch. Training: batches 0, 1, ... of 25 videos and, for longer games, batches
# 100, 101, ... of 5 videos, seed 7,000,000 + 1000 * swaps + batch (+ 500 for cards). Cup x16: 20 batches of 5 videos.
MAIN = {'cup': 12, 'card': 6}
EXTRA = {'cup': {3: 6, 4: 6, 5: 11, 6: 11, 7: 11, 8: 11}, 'card': {3: 3, 4: 3, 5: 3, 6: 5, 7: 5, 8: 5}}
LONG_SEED = 20261116
QUESTION = ('Which cup contains the ball at the end of the video?\n(A) Left\n(B) Middle\n(C) Right\n'
            'Output your final answer (A, B, or C) in the format: $\\boxed{<option>}$.')


def serve(folder):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=folder)
    h.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def export_batch(browser, port, task, seed, swaps, count):
    ctx = browser.new_context(accept_downloads=True)
    ctx.add_init_script(SEEDED_RANDOM % seed)
    page = ctx.new_page()
    page.goto(f'http://127.0.0.1:{port}/{task}.html', wait_until='networkidle', timeout=120000)
    page.wait_for_timeout(2000)
    if task == 'card':
        assert str(page.evaluate("() => document.getElementById('anim-duration').value")) == '2000'
    assert str(page.evaluate(SETUP, [swaps, count])) == str(swaps)
    with page.expect_download(timeout=6 * 3600 * 1000) as dl:
        page.click('#export-button')
    data = open(dl.value.path(), 'rb').read()
    ctx.close()
    return zipfile.ZipFile(io.BytesIO(data))


def track(task, m):
    """-> pos[0..S] (target position after each swap, 1 = left; pos[0] = initial) and the two positions of every swap."""
    if task == 'cup':
        ball = str(m['initial']['cup'])
        arrs = ['123'] + list(m['intermediate'])
        pos = [a.index(ball) + 1 for a in arrs]
        sw = [[i + 1 for i in range(3) if a[i] != b[i]] for a, b in zip(arrs[:-1], arrs[1:])]
        assert pos[-1] == m['ground_truth']['cup']
    else:
        queen = [c['card'] for c in m['initial'] if c['card'].startswith('Q')][0]
        states = [m['initial']] + list(m['intermediate'])
        pos = [[c['position'] for c in s if c['card'] == queen][0] for s in states]
        sw = [sorted(ca['position'] for ca, cb in zip(a, b) if ca['position'] != cb['position'])
              for a, b in zip(states[:-1], states[1:])]
    assert all(len(s) == 2 for s in sw)
    return pos, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generator_dir', required=True, help='folder with cup.html and card.html')
    ap.add_argument('--split', required=True, choices=['train', 'long'])
    ap.add_argument('--task', default='cup', choices=['cup', 'card'])
    ap.add_argument('--swaps', type=int, default=16, help='--split train: 1-8')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.split == 'train':
        batches = [(b, 25) for b in range(MAIN[a.task])] + [(100 + b, 5) for b in range(EXTRA[a.task].get(a.swaps, 0))]
    else:
        batches = [(b, 5) for b in range(20)]
    root = os.path.join(a.out, a.task) if a.split == 'train' else a.out
    vdir = os.path.join(root, 'videos')
    os.makedirs(vdir, exist_ok=True)
    port = serve(os.path.abspath(a.generator_dir))
    with sync_playwright() as p:
        browser = p.chromium.launch(args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
        for b, cnt in batches:
            part = os.path.join(root, f'part_s{a.swaps}_b{b:03d}.json' if a.split == 'train' else f'part_{b:03d}.json')
            if os.path.exists(part):
                continue
            seed = (7_000_000 + 1000 * a.swaps + b + (500 if a.task == 'card' else 0)) if a.split == 'train' else LONG_SEED + b
            t0 = time.time()
            z = export_batch(browser, port, a.task, seed, a.swaps, cnt)
            rows = []
            for k, m in enumerate(json.loads(z.read(f'{a.task}.json'))):
                name = f'{a.task}{a.swaps}_{b * cnt + k:04d}.mp4'
                open(os.path.join(vdir, name), 'wb').write(z.read(m['video']))
                assert m['game_settings']['swap_count'] == a.swaps and len(m['intermediate']) == a.swaps
                if a.split == 'train':
                    pos, sw = track(a.task, m)
                    rows.append(dict(video=name, task=a.task, swaps_n=a.swaps, seed=seed,
                                     total_frames=m['total_frames'], fps=m['fps'], pos=pos, swaps=sw, **TIMING[a.task]))
                else:
                    rows.append(dict(m, video=name, seed=seed, question=QUESTION, answer='ABC'[m['ground_truth']['cup'] - 1]))
            json.dump(rows, open(part, 'w'), indent=1)
            print(f'{a.task} S={a.swaps} batch {b}: {cnt} videos, {time.time() - t0:.0f} s', flush=True)
        browser.close()
    if a.split == 'long':
        rows = sorted((r for f in sorted(os.listdir(root)) if f.startswith('part_')
                       for r in json.load(open(os.path.join(root, f)))), key=lambda r: r['video'])
        json.dump(rows, open(os.path.join(root, 'QA.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
