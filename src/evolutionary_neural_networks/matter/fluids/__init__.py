"""Fluid simulation for the material world (ADR 0020, layer 3).

`flow.py` runs the full solver for one tick. It uses `pressure.py`, `diffusion.py` and the shared helpers in
`parcels.py`. `column.py` and `pipe.py` are isolated reference models.
"""
