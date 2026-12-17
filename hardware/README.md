# YuHou Humanoid: hardware

The physical YuHou (570 mm, 20 DoF). The CAD is Python: every printed part, hole and screw is generated, and the
URDF, MuJoCo model, drawings and BOM are derived from it.

- **[`mechanical/`](mechanical/README.md)**: parametric CAD, printable STL/STEP, drawings and the generated URDF.
  - `check.py`: clearances and tool access over the gait.
  - `gen_urdf.py`: writes `yuhou_cad.urdf` (masses, inertias, joint limits) from the CAD.
  - `gen_docs.py`, `gen_manual.py`: print files and the assembly manual.
  - `drawings.py`, `drawings_parts.py`: part and assembly drawings (`YH0-*`) in `docs/mechanical/drawings/`.
- **[`electrical/`](electrical/README.md)**: mainboard, power tray, wiring and pinouts.
