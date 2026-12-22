"""Log the 3D quantizer search (32 random lattices, default schedule): which lattice wins rounding error."""
from collections import Counter
from spheres.quantizer import QuantConfig, analyse, search
h = search(QuantConfig(dim=3, trials=32))
out = analyse(h)
print("3D quantizer search, 32 random lattices:", dict(Counter(o["name"] for o in out)))
print("best G:", min(o["G"] if "G" in o else o.get("nsm", 9) for o in out))
