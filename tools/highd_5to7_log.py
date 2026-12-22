"""Log the small-cell lattice search in 5, 6 and 7 dimensions (64 random lattices, seed 0)."""
from collections import Counter
from spheres.highd import HighDConfig, relax_lattices, analyse
KNOWN = {5: "D5", 6: "E6", 7: "E7"}
for steps in (4000, 20000):
    for d in (5, 6, 7):
        h = relax_lattices(HighDConfig(dim=d, trials=64, steps=steps, seed=0))
        out, _ = analyse(h)
        c = Counter(o["name"] for o in out)
        print(f"dim={d} steps={steps}: {KNOWN[d]} found {c.get(KNOWN[d], 0)}/64  best density "
              f"{max(o['density'] for o in out):.5f}  all={dict(c)}", flush=True)
