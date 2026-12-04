# Chamfers and deburring

## Read the chamfer angle: included or per side
- **Rule:** Before choosing the tool, check whether the drawing's angle, and the cutter's, is the included angle or the angle per side, and whether it is measured from the vertical or the horizontal. A 0.5 x 45 degree edge chamfer needs a 90 degree included cutter; a 60 degree included cutter makes 30 degree walls.
- **Why:** The cutter's angle must match the part's (Harvey Tool); catalogues and drawings give some angles per side and others included, so a misread doubles or halves the angle.
- **In CNC Studio:** `A` on a CHAMFER, SPOT, DRILL or ENGRAVE tool is the included angle, so `(TOOL T6 CHAMFER D10 A90 ...)` cuts 45 degrees per side; a CAM header's `TAPER=45DEG` on a chamfer mill is read as the half angle and doubled. When the angle matters, check it with `inspect_part`, a section across the edge.
- **Source:** https://www.harveyperformance.com/in-the-loupe/selecting-the-right-chamfer-cutter-tip-geometry/

## Cut the chamfer with the cone, the point below the edge
- **Rule:** Run a chamfer mill so the edge is cut by the cone a little above the point, not by the point itself: put the tip somewhat below the edge (for a small edge break about 1-1.5 mm) and offset the path outward. For a 90 degree cutter with a sharp point the tool-centre path lies (tip depth - chamfer width) outside the wall: a 0.3 x 45 degree chamfer with the tip 1.5 mm down runs 1.2 mm outside the wall. With a flat-tipped cutter, add half the flat's diameter, or use the catalogue's distance to the theoretical sharp corner.
- **Why:** The point is the weakest part of a chamfer cutter and cuts at almost no surface speed, so it chips and leaves a poor edge; flat-tipped cutters remove that weak point, and their catalogues give the distance to the theoretical sharp corner for programming (Harvey Tool). Deburring uses only a small part of the cutting face at a very light depth.
- **In CNC Studio:** Program the tool-centre path directly with a chamfer mill, without G41/G42: comp offsets by the tool's nominal radius (D/2 from the tool table), not by the radius where the cone actually cuts. A CHAMFER tool is pointed unless defined otherwise. At the chosen tip depth check that the point clears floors below the edge and the vise jaws.
- **Source:** https://www.harveyperformance.com/in-the-loupe/selecting-the-right-chamfer-cutter-tip-geometry/ | https://www.harveyperformance.com/in-the-loupe/multiple-uses-chamfer-mill/

## Chamfer a tapped hole slightly over the thread's major diameter
- **Rule:** Countersink a hole that will be tapped with a 90 degree tool to a diameter about 0.25-0.4 mm larger than the thread's major diameter (M8: about D8.3-8.4). The usual order is drill, chamfer, tap; a 90 degree spot drill can spot and chamfer in one pass ahead of an HSS drill, but not ahead of 140 degree carbide drills, whose corners it chips.
- **Why:** Tapping raises a burr at the first thread; without a chamfer it stops the mating part seating flat, and when pressed down it deforms the thread and invites cross-threading (CTE).
- **In CNC Studio:** This refines iteration2.md's "chamfer last": chamfering before the tap, in the spot-drill pass, saves a tool change; chamfering after the tap also works. With a pointed 90 degree SPOT or CHAMFER tool the depth is half the chamfer diameter (next entry): M8, chamfer D8.4, `G82 ... Z-4.2 P200`. The mill simulator cuts a tap as a plain bore at its diameter (system.md), so the chamfer shows in the measured geometry as a larger diameter at the hole's mouth.
- **Source:** https://ctemag.com/articles/chamfers-and-countersinks-halt-burr-formation/

## Countersink depth is half the chamfer diameter with a 90 degree point
- **Rule:** For a tool ground to a sharp point the depth below the surface is Z = (D/2) x cot(A/2), with D the chamfer (countersink) diameter and A the included angle: 90 degrees gives Z = D/2, 120 degrees Z = 0.289 x D, 82 degrees Z = 0.575 x D. For a tool with a flat tip of diameter T, the flat goes ((D - T)/2) x cot(A/2) below the surface.
- **Why:** Machinery's Handbook warns that the simple formula assumes a sharp point; ignoring a tip flat or chisel makes the chamfer too deep and too large.
- **In CNC Studio:** SPOT and CHAMFER tools are pointed by default (A90 unless given), so a D6.6 chamfer on an M6 hole is `Z-3.3` from the top face. Chamfer the outer edges of a part by contouring with the cone (entry above), not by plunging.
- **Source:** https://online.flippingbook.com/view/954192180/1017

## Keep exit burrs small and deburr by machine
- **Rule:** Burrs form where the cutter leaves the material: make it leave on a thin chip (climb milling exits thin, or reposition the cutter), lower fz at a fragile exit edge, and break edges with a light chamfer-mill pass instead of by hand. In aluminium a chip that is too thin (maximum chip under about 0.1 mm) smears into burrs; in stainless and other work-hardening alloys burrs come from notch wear, so use round or large-radius inserts at a depth of about half the radius.
- **Why:** Sandvik's milling troubleshooting gives a thinner chip at exit and a lower fz against frittered edges and ap = 0.5 x the insert radius against burrs in stainless and HRSA, and its materials guide links too-thin chips in aluminium to burrs; Harvey Tool notes that deburring with a chamfer mill is faster than by hand.
- **In CNC Studio:** Finish the walls first and break the edges after, so the chamfer pass removes the finishing burr (iteration2.md: chamfer last). Put any manual deburring in a plain comment for the operator, which survives Export, e.g. `(DEBURR GROOVE EXITS BY HAND)`. Chip sizes for aluminium: materials/aluminium.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/milling/troubleshooting-milling | https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials | https://www.harveyperformance.com/in-the-loupe/multiple-uses-chamfer-mill/
