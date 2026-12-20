# rattle-forge3d

3D-without-Blender lane of software-factory (`software_factory/forge3d.py`),
written around a Rattle contract (`contracts/rattle-forge3d.md`, verdict core
in `src/lib.rt`). Inspired by wrong-nebula/sculta (GPL-3.0, external engine
only, never copied), jolteon (MIT), hullyeah (dual MIT/Apache-2.0), and
bonedry (MIT); independent MIT implementation, Python 3.11+ stdlib only.

Pipe DSL extensions with voxel/SDF-grid CSG, mesh cleanup/repair, semantic
selectors, transactional snapshots/undo, auto-rig + animation clips, fast
preview render proof, GLB/OBJ/STL export, completeness inventory, and a
naive-vs-fast weld bench with identical-output check.
