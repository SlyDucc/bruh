"""Physics passes for the material world (ADR 0012, layer 3).

Each pass is a pure function in its own module or package. A pass
reads only chemistry data and cell state, and never imports another
pass. Shared grid helpers live in `cells.py`.
"""
