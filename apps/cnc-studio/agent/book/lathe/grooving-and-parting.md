# Grooving and parting off

## Cut the parting feed by up to 75 % for the last 2 mm to centre
- **Rule:** Part off at the insert's normal feed until about 2 mm from the centre (Ø4 in diameter terms), then cut the feed by up to 75 % for the rest of the cut.
- **Why:** Parting breakages happen at the centre: the cutting speed falls toward zero, the forces rise and the part starts to bend off. A low feed there increases tool life drastically, while the higher feed out at the periphery keeps the cut productive.
- **In CNC Studio:** Two moves, e.g. `G01 X4. F0.1` then `X1. F0.03`, under G96 with the G50 limit (the rpm clamps near the centre). The craft checks do not judge groove tools, so nothing will flag a missing feed reduction: it is yours to program.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/parting-and-grooving/parting-off | https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf

## Stop the parting feed just short of centre
- **Rule:** Stop about 0.5 mm before the centre (X1. on the diameter) and let the part drop off by its own weight; when a sub-spindle pulls it off, stop about 1 mm before the centre and leave a Ø1 mm pip to be pulled. Never feed through the centre. A front-angled (pip-free) insert leaves less pip and burr on the part, but use it only for overhangs under 13 mm; use neutral inserts beyond that.
- **Why:** Feeding through the centre pushes the edge into a core that is already breaking away, and that breaks inserts. A front angle adds axial force and bending, so it only works on a short, stiff blade.
- **In CNC Studio:** `G01 X1.` at the reduced feed is right for the machine. The simulation separates the piece only when the cut reaches the axis, or the bore on a tube (the report then says "Parted off at Z…"), so on a solid bar after X1. it still shows the part hanging on a Ø1 mm pip: that is expected; say so rather than feeding through the centre.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/parting-and-grooving/parting-off | https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf

## Part off close to the chuck with the edge on centre
- **Rule:** Put the parting cut as close to the chuck as the part allows and keep the blade overhang short: up to 1.5 × the blade height the geometry's normal feed works, beyond it use the low end of the feed range. Set the edge on centre height within ±0.1 mm; with a long blade overhang up to 0.1 mm above centre to make up for it bending down. Below centre the pip grows and the insert breaks; above centre it breaks or wears fast on the flank.
- **Why:** A short overhang increases stability dramatically: the blade's bending grows with the cube of its overhang.
- **In CNC Studio:** The stick-out is set by `(STOCK D.. L..)` (the chuck face is at Z = -L) and the grip by `(CHUCK GRIP ..)`; leave only the parting width plus a little clearance between the part's back face and the chuck. The simulator reports a tool or holder that reaches the chuck. When centre height and blade overhang matter, put them in a plain comment for the operator.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/parting-and-grooving/parting-off | https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf

## Choose the parting width from the bar diameter
- **Rule:** Sandvik's insert widths for parting off: bar up to Ø10: 1.0 mm; Ø10-25: 1.5; Ø25-40: 2.0; Ø40-50: 2.5; Ø50-65: 3.0. A narrower insert saves material and force, a wider one is stiffer. The blade must reach past the centre without the holder touching the part.
- **Why:** Width trades stiffness against the material turned into chips and the cutting force on a long, thin blade.
- **In CNC Studio:** Define the parting tool as a GROOVE with its width and blade length, e.g. `(TOOL T7 GROOVE W2 H25 "PARTING 2 MM")`; H must exceed the bar's radius or the holder hits (the library's T3 is W3 with the default H16, enough for about Ø30). With the default REF1 the programmed Z is the chuck-side edge of the blade, so a part of length L (Z0 on its front face) is parted at Z = -L - W; with REF3 at Z = -L.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/parting-and-grooving/parting-off

## Rough wide grooves with overlapping G75 plunges
- **Rule:** A groove deeper than it is wide: plunge side by side (multiple grooving), pecking to break the chip; Sandvik leaves the last rings thinner than the insert width minus twice its corner radius and raises the feed 30-50 % on them. A groove wider than it is deep: plunge turning, a plunge followed by turning sideways, stopping before the shoulder. Finish the walls and floor afterwards with a light pass.
- **Why:** A plunge cuts on the front edge only, with chips that break and no side load; rings or steps narrower than the edge come off without pushing the blade sideways.
- **In CNC Studio:** `G75 R0.5` / `G75 X(floor Ø) Z(last plunge) P(peck depth, µm, radius) Q(shift between plunges, µm) F..`. With Q no larger than the width minus twice the corner radius (W3 R0.2: Q2600 or less) the plunges overlap and leave a flat floor; Haas's example shifts 0.2 in with a 0.25 in blade. Set the start and end Z by the tool's reference corner (REF1 = chuck-side edge).
- **Source:** https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf | https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Finish grooves with side cuts deeper than the corner radius
- **Rule:** When turning sideways or finishing with a grooving insert, take a depth of cut larger than the insert's corner radius (Sandvik: 0.5-1.0 mm radially and axially for finishing) and never more than 75 % of the insert width; keep the feed high enough relative to the depth that the blade bends slightly and wipes. Avoid turning with long, thin blades.
- **Why:** In side turning the blade bends sideways with the cube of its overhang; a cut thinner than the corner radius, or too low a feed, makes it rub, vibrate and leave a poor surface.
- **In CNC Studio:** After the G75 roughing, leave about 0.5 mm on each wall and the floor, then finish each wall with a plunge along it to the floor and a move across the floor. The craft checks skip groove tools, so read the depth of cut for the groove tool in the engagement report yourself.
- **Source:** https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf

## Groove bores from the bottom outward
- **Rule:** In internal grooving start at the bottom of the hole and work outward, so the chips are steered out of the hole; plunge turning gives the best chip control and stability; use light-cutting geometries, a narrower insert and smaller corner radii, and plenty of coolant. Bar overhang: the grooving figures in lathe/boring-and-drilling.
- **Why:** Chips trapped in a bore get recut and jam the insert; a smaller bar evacuates chips better but is less stable.
- **In CNC Studio:** A GROOVE tool defined by a TOOL line is an external blade that plunges toward the axis. Before programming an internal groove, check the Tools tab for an imported groove bar (a grooving tool with its edge facing +X); if there is none, tell the user the simulator cannot cut an internal groove, rather than faking it with the external blade.
- **Source:** https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf
