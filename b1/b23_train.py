"""B23 2.4: F (B20) and the A_r line (B21, 1000 steps) trained again with training seed S: only the random numbers of the batches and of dropout
change; data, start checkpoints, lr, steps, checkpoint choice as in b20_w / b21_ar (their source is run with the seeds replaced).
python -m b1.b23_train S            train both, then F-eL + A_r with them (b23_gen T{S} rtail 1 a)
-> b1/out/b23/m/F_t{S}.pt (+ F_t{S}/ all checkpoints), b1/out/b23/ar_t{S}/"""
import inspect
import os
import shutil
import subprocess
import sys

from b1.prep import OUT

BD = f'{OUT}/b23'


def reseed(mod, name, s):
    src = inspect.getsource(getattr(mod, name))
    n = 0
    for k in (0, 1):
        n += src.count(f'manual_seed({k})')
        src = src.replace(f'manual_seed({k})', f'manual_seed({1000 * s + k})')
    assert n == 2, (name, n)
    exec(compile(src, f'<{name} seed {s}>', 'exec'), mod.__dict__)


def train_f(s):
    import b1.b20_w as W
    W.MD = f'{BD}/m/F_t{s}'
    reseed(W, 'main', s)
    W.main('F')
    shutil.copy(f'{W.MD}/F.pt', f'{BD}/m/F_t{s}.pt')


def train_ar(s):
    import b1.b21_ar as A
    A.AD = f'{BD}/ar_t{s}'
    reseed(A, 'train_amp', s), reseed(A, 'train_df', s)
    o = A.train_amp()
    A.train_df(o['ARN'])


if __name__ == '__main__':
    s = int(sys.argv[1])
    if len(sys.argv) > 2:
        (train_f if sys.argv[2] == 'F' else train_ar)(s)
    else:
        os.makedirs(f'{BD}/m', exist_ok=True)
        for a in (['b1.b23_train', str(s), 'F'], ['b1.b23_train', str(s), 'AR'], ['b1.b23_gen', f'T{s}', 'rtail', '1', 'a']):
            r = subprocess.run([sys.executable, '-m', *a]).returncode
            print('task', a, 'exit', r, flush=True)
            if r:
                sys.exit(r)
