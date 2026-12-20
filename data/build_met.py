"""MET-Bench Shell (huggingface.co/datasets: the MET-Bench shell split, parquet files) -> training arrays and test videos.

  met_train.npz : the 50,000 training games of 100 swaps (actions A, states S), the three official swap images, and the keys
                  of every test game prefix, so that data.METTrain never samples a run that equals a test game.
  videos + qa.json : one official swap image per swap, shown as one frame group (2 identical frames) at 8 fps;
                  met = the 500 evaluation-test games (10 swaps); shell30 / shell50 / shell100 = the first 100 full-test games
                  cut at 30 / 50 / 100 swaps (Shell x50 is the main longer set of the paper).
  python data/build_met.py --parquet_dir $DATA/met_bench_shell/hf --out $DATA/met_bench
"""
import argparse
import io
import json
import os
import subprocess

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def code(a):                                              # '1 swap 2' -> 12
    return int(a[0]) * 10 + int(a[-1])


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return 'ffmpeg'


def write_video(images, path, fps=8):
    frames = np.stack([np.asarray(Image.open(io.BytesIO(im['bytes'])).convert('RGB')) for im in images for _ in range(2)])
    h, w = frames.shape[1:3]
    p = subprocess.run([ffmpeg(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                        '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', '-g', str(fps),
                        '-an', path], input=frames.tobytes(), capture_output=True)
    assert p.returncode == 0, p.stderr.decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet_dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'videos'), exist_ok=True)
    pd = lambda name: os.path.join(a.parquet_dir, f'{name}.parquet')  # noqa: E731

    # training split
    t = pq.read_table(pd('full-train'), columns=['actions', 'states'])
    A = np.array([[code(x) for x in r] for r in t.column('actions').to_pylist()], np.int16)
    S = np.array(t.column('states').to_pylist(), np.int8)
    imgs = {}
    for r in pq.read_table(pd('full-train')).slice(0, 50).to_pylist():
        for x, im in zip(r['actions'], r['image_actions']):
            imgs.setdefault(code(x), im['bytes'])
    keys = []
    for r in pq.read_table(pd('evaluation-test'), columns=['actions', 'states']).to_pylist():
        keys.append('10:%d:' % r['states'][0] + ','.join(str(code(x)) for x in r['actions'][:10]))
    for r in pq.read_table(pd('full-test'), columns=['actions', 'states']).slice(0, 150).to_pylist():
        for L in (10, 20, 30, 40, 50, 100):
            keys.append('%d:%d:' % (L, r['states'][0]) + ','.join(str(code(x)) for x in r['actions'][:L]))
    np.savez(os.path.join(a.out, 'met_train.npz'), A=A, S=S, test_keys=np.array(sorted(set(keys))),
             **{f'img{k}': np.frombuffer(imgs[k], np.uint8) for k in (12, 13, 23)})
    print('train', A.shape, 'test keys', len(set(keys)), flush=True)

    # test sets
    qa = {'met': []}
    for r in pq.read_table(pd('evaluation-test')).to_pylist():
        name = f'videos/{r["example_id"]}.mp4'
        write_video(r['image_actions'], os.path.join(a.out, name))
        qa['met'].append(dict(video=name, initial_state=int(r['states'][0]), final_state=int(r['states'][-1])))
    rows = pq.read_table(pd('full-test')).slice(0, 100).to_pylist()
    for L in (30, 50, 100):
        qa[f'shell{L}'] = []
        for r in rows:
            name = f'videos/{r["example_id"]}_L{L}.mp4'
            write_video(r['image_actions'][:L], os.path.join(a.out, name))
            qa[f'shell{L}'].append(dict(video=name, initial_state=int(r['states'][0]), final_state=int(r['states'][L])))
    json.dump(qa, open(os.path.join(a.out, 'qa.json'), 'w'), indent=1)
    print({k: len(v) for k, v in qa.items()})


if __name__ == '__main__':
    main()
