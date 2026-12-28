# Fusion and DXF files

`POST /api/cad?name=…` runs `read.py` on the file (one at a time, a process of its own, 10 minutes and `CAD_MEMORY_MB` at most, 280 MB per file; it waits in `DATA_DIR/tmp` meanwhile) and gets JSON back.

**Fusion (`.f3d`, `.f3z`)** becomes the target part, the way a STEP does:

1. `buildf3d` (MIT, from PyPI) opens the archive and says which bodies are visible and where each one stands.
2. `asm_step.py` writes those bodies as STEP. It is ours, written from the format notes of ezf3d (MIT). A body is written whole or not at all.
3. The browser reads that STEP with OpenCascade like any other, then checks every body: there, closed, and as large as Fusion says (`brokenBodies` in `model.js`, `openEdges` in `occt-worker.js`). If one fails, nothing is loaded and the message says which. What else is in the file is then still attached for Claude.
4. `fusion.py` turns the rest into text: components, parameters with their expressions, timeline, sketches, and the CAM side (setups, operations, tools; Fusion keeps it as XML). A short form goes with every message; Claude looks up the rest with `read_cad_file` (Iteration 2).

`ezf3d/` holds five files of [ezf3d](https://github.com/AlexSabaka/ezf3d) at 97fe90a, unchanged, for the timeline and the sketches.

**DXF** is attached as a drawing, not as a target: `dxf.py` (on `ezdxf`, MIT) lists contours in travelling order with G02/G03 direction, circles by diameter, dimensions with tolerances and texts, in millimetres, and draws a picture.

## What it does not do

- Where a sketch's plane sits in the part is not read, nor splines, ellipses and text inside a sketch.
- Library materials are numbers in the file; only Fusion's default steel is named.
- Toolpaths themselves are not read, only the settings behind them.
- A file saved without its history (or by a version not seen yet) may give a shape and few parameters. It then says what it could not read.
- Large machine assemblies can take minutes; after ten the browser gives up. Hide everything but the part.

## How it was checked (2026-12-28)

30 public designs that come with Fusion's own STEP export: 25 from GitHub (openbikesensor/OpenBikeSensor3dPrintableCase, digunderground/secura, rmeertens/PlotterTwist, Salicylic-acid3/GL516_Case, sparkfun/SIK_Case_Inserts) and the 5 fixtures of J-W-Smith/f3d2step. Every body in Fusion's STEP has its twin here with the same volume, size and place, assemblies of 222 and 358 bodies and modelled threads included. The one difference above rounding is a shelled loft (+0.5 % volume, 0.01 mm on a 1 mm wall, the mesh tolerance). Of 21 more designs without a STEP, 20 come out whole and one, a ring that touches itself in a point, is refused.

The files are not kept here. To check a change: read each one with `python3 -I cad/read.py FILE NAME`, take `step` from the JSON, read both STEP files with occt-import-js and compare volume and bounds per body.
