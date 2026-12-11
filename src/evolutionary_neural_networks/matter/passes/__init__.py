"""Physics passes for the material world (ADR 0012, layer 3).

Each pass is a pure function in its own module. A pass reads only
chemistry data and cell state. Pass modules never import other pass
modules. Shared grid helpers live in `cells.py`.
"""
