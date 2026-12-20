"""B23 final CPU jobs. python -m b1.b23_final div     all diversity parts at once, then the table"""
import subprocess
import sys

if __name__ == '__main__':
    P = {n: subprocess.Popen([sys.executable, '-m', 'b1.b23_div', 'part', n]) for n in ('S1', 'F-eLa', 'rtail', 'rm1')}
    print({n: p.wait() for n, p in P.items()}, flush=True)
    print('tab', subprocess.run([sys.executable, '-m', 'b1.b23_div', 'tab']).returncode, flush=True)
