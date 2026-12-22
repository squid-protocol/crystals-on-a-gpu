#!/bin/bash
# 4D retry after OOM (GPU shared with ollama), 2026-12-22
set -x
.venv/bin/python -u run_fast.py --mode spheres --dim 4 --n 4096 --replicas 8 --hold-pstar 16 20 24 28 --max-steps 1000000 > results/fast/spheres_D4.log 2>&1
.venv/bin/python -u run_fast.py --mode atoms --dim 4 --n 4096 --replicas 2 > results/fast/atoms_D4.log 2>&1
