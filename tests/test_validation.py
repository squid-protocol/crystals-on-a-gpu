"""Validation suite: the tool must reproduce known answers and must never fake a result.

    .venv/bin/python -m pytest -q tests
"""
import math

import numpy as np
import pytest
import torch

from spheres.analyze import KNOWN_DENSITY, describe, reference_lattices
from spheres.lattice_id import catalogue, idealize, identify

CUDA = torch.cuda.is_available()

# textbook values (Conway & Sloane): kissing numbers and densities of root lattices
KNOWN = {"A2": (6, 0.90690), "A3": (12, 0.74048), "D4": (24, 0.61685), "D5": (40, 0.46526),
         "E6": (72, 0.37295), "E7": (126, 0.29530), "E8": (240, 0.25367)}


@pytest.mark.parametrize("name", list(KNOWN))
def test_catalogue_matches_textbook(name):
    d = int(name[1:])
    inv = catalogue(d)[name]
    kiss, dens = KNOWN[name]
    assert inv["kissing"] == kiss
    assert inv["density"] == pytest.approx(dens, abs=1e-5)


def test_e8_theta_series():
    shells = catalogue(8)["E8"]["shells"]
    assert [c for _, c in shells[:3]] == [240, 2160, 6720]


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_reference_lattices_through_small_cell_analysis(d):
    for name, (s, h) in reference_lattices()[d].items():
        x = describe(s, h)
        assert x["density"] == pytest.approx(KNOWN_DENSITY[d], abs=1e-5)
        assert x["uniform_environment"]


def test_idealize_recovers_disguised_d4():
    rng = np.random.default_rng(0)
    s, h = reference_lattices()[4]["D4 (24-cell)"]
    M = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 3]])   # index-3 cell
    pts = np.array([[0, 0, 0, 0], [0, 0, 0, 1 / 3], [0, 0, 0, 2 / 3]]) + 0.003 * rng.standard_normal((3, 4))
    r = idealize(pts, M @ h.numpy())
    assert r["is_lattice"] and r["ideal"] is not None
    assert identify(r["ideal"]) == "D4"
    assert r["ideal"]["density"] == pytest.approx(math.pi ** 2 / 16, abs=1e-9)


def test_hcp_is_not_a_lattice():
    s, h = reference_lattices()[3]["HCP"]
    assert not idealize(s.numpy(), h.numpy())["is_lattice"]


def test_relaxed_density_is_exact_not_optimistic():
    """A slightly squashed D4 must report LOWER density than ideal D4 (exact enumeration)."""
    s, h = reference_lattices()[4]["D4 (24-cell)"]
    hq = h.numpy() @ np.diag([1.0, 1.0, 1.0, 0.97])
    r = idealize(np.zeros((1, 4)), hq)
    assert r["relaxed"]["density"] < math.pi ** 2 / 16


@pytest.mark.skipif(not CUDA, reason="needs GPU")
def test_small_cell_search_finds_hexagonal_and_never_beats_optimum():
    from spheres.analyze import density
    from spheres.sim import RelaxConfig, relax
    cfg = RelaxConfig(dim=2, n_points=2, trials=32, steps=1500)
    s, h = relax(cfg)
    dens = torch.tensor([density(s[i], h[i]) for i in range(cfg.trials)])
    assert dens.max() <= KNOWN_DENSITY[2] + 1e-4          # never better than proven optimum
    assert (dens > 0.999 * KNOWN_DENSITY[2]).float().mean() > 0.5


@pytest.mark.skipif(not CUDA, reason="needs GPU")
def test_highd_finds_d4():
    from spheres.highd import HighDConfig, analyse, relax_lattices
    h = relax_lattices(HighDConfig(dim=4, trials=32, steps=2000))
    out, groups = analyse(h)
    assert groups[0]["name"] == "D4"
    assert max(o["density"] for o in out) <= KNOWN_DENSITY[4] + 1e-6


@pytest.mark.skipif(not CUDA, reason="needs GPU")
@pytest.mark.parametrize("pot", ["soft", "lj"])
def test_fast_engine_forces_match_reference_engine(pot):
    from spheres.bulk import Bulk, BulkConfig
    from spheres.fast import FastConfig, FastSim
    kw = dict(potential=pot, barostat=pot == "soft")
    f = FastSim(FastConfig(dim=3, n=600, replicas=1, phi0=0.5, **kw))
    b = Bulk(BulkConfig(dim=3, n=600, phi0=0.5, **kw))
    b.s, b.h = f.s[0].clone(), f.h[0].clone()
    b._rebuild()
    f.s.copy_(b.s[None]); f.h.copy_(b.h[None]); f._rebuild()
    Fo, Uo, _ = b.forces()
    f._forces()
    assert torch.allclose(f.F[0], Fo, atol=1e-3, rtol=1e-4)
    assert f.U.item() == pytest.approx(Uo.item(), rel=1e-5)


# ------------------------------------------------------------------ quantizers
NSM_LIT = {(2, "A2"): 0.0801875, (3, "A3*"): 0.0785433, (4, "D4"): 0.0766030, (8, "E8"): 0.0716821}


@pytest.mark.skipif(not CUDA, reason="needs GPU")
@pytest.mark.parametrize("d,name", list(NSM_LIT))
def test_nsm_matches_literature(d, name):
    from spheres.quantizer import reference_nsm
    g, se = reference_nsm(d, samples=200_000)[name]
    assert abs(g - NSM_LIT[(d, name)]) < 4 * se + 1e-5


@pytest.mark.skipif(not CUDA, reason="needs GPU")
def test_cube_nsm_is_one_twelfth():
    from spheres.quantizer import nsm
    g, se = nsm(torch.eye(5, device="cuda")[None], samples=200_000)
    assert abs(g.item() - 1 / 12) < 4 * se.item()


@pytest.mark.skipif(not CUDA, reason="needs GPU")
def test_quantizer_search_finds_bcc_not_fcc():
    """The densest 3D packing is FCC, but the best 3D quantizer is BCC (A3*)."""
    from collections import Counter
    from spheres.quantizer import QuantConfig, analyse, search
    h = search(QuantConfig(dim=3, trials=16, steps=3000))
    names = Counter(o["name"] for o in analyse(h, samples=50_000))
    assert names.most_common(1)[0][0] in ("A3*", "D3*")
