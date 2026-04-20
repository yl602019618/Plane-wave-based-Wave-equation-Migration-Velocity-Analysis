"""PW-WEMVA — PyTorch GPU implementation.

Self-contained port of the Bowen Guo plane-wave WEMVA reproduction
(originally in ``pwmva_py``). All FD kernels (migration, wavepath) run on
GPU via batched ``torch`` ops; warping (DP) is parallelized across plane
waves via a CPU process pool.

Usage::

    python scripts/t4_invert_torch.py --nit 20 --gpu 0
"""
__version__ = "1.0.0"
