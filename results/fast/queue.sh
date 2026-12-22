#!/bin/bash
# fast-engine queue, 2026-12-22
set -x
.venv/bin/python -u run_fast.py --mode atoms --dim 3 --n 2000 --replicas 8 > results/fast/atoms_D3.log 2>&1
.venv/bin/python -u run_fast.py --mode spheres --dim 4 --n 4096 --replicas 8 --hold-pstar 16 20 24 28 --max-steps 1000000 > results/fast/spheres_D4.log 2>&1
.venv/bin/python -u run_fast.py --mode atoms --dim 4 --n 4096 --replicas 4 > results/fast/atoms_D4.log 2>&1
