# Control: 20,000 steps of work, but the noise phase lasts only 2,800 steps (as in the 4,000-step run).
from spheres.highd import HighDConfig, relax_lattices, analyse
for seed in [0,1,2]:
    h=relax_lattices(HighDConfig(dim=8, trials=64, steps=20000, seed=seed, quench_frac=1-2800/20000))
    out,_=analyse(h); n=sum(1 for o in out if o['name']=='E8')
    print(f"seed={seed} steps=20000 noise_steps=2800: E8 found {n}/64  best density {max(o['density'] for o in out):.5f}", flush=True)
