"""Plane-wave 2D acoustic FD forward modeling with free-surface boundary.

Reproduces the common-plane-wave gathers of pwmva_package (Guo 2017) at
41-shot mean NZC = 0.9247 against the reference `fdcsg_f40/cpg_*.bin`.
"""
from .fd2d import run_modeling_fs
from .source import ricker
from .io import load_vel, load_p, load_coord

__all__ = ["run_modeling_fs", "ricker", "load_vel", "load_p", "load_coord"]
