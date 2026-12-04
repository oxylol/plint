# Face milling

## Never use a face mill as wide as the face
- **Rule:** Pick a face mill 1.2 to 1.5 times as wide as the face it takes in one pass (a width of cut of roughly 65-80 % of D). A cutter about as wide as the face (D = width) is the worst choice. A face wider than the cutter is taken in several passes, the cutter centre inside the face on every pass.
- **Why:** With D = width the inserts enter and leave at the rim, where the chip is thinnest, so they rub: poor finish and short insert life. A modest overhang moves entry and exit away from the zero-thickness rim.
- **In CNC Studio:** E.g. `(TOOL T1 FACE D63 Z5 "FACE MILL D63")` for a face up to about 50 mm wide. The engagement report gives ae in mm and % of Ø per pass. Same rule as iteration2's "20-50 % wider than the surface".
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/face-milling | https://www.mmc-carbide.com/permanent/courses/73/selecting-the-tool-diamter---setting-position.html

## Shift the face mill to the left of the face centreline
- **Rule:** With M03, put the cutter axis to the left of the face's centreline as seen in the feed direction (feeding +X: toward +Y). The inserts then enter near the axis with a thick chip and leave near the rim with a thin one. Offset as far as the cutter still covers the far edge with a millimetre or two to spare: offset at most (D - width)/2. Example: D63 over a 50 mm face (Y-25..25) fed in +X: pass at Y5, the cutter reaches Y-26.5. Why never centred: see filip/tricks.md.
- **Why:** Thick-to-thin is down-milling. The exit is the sensitive moment for carbide, and thick exit chips break edges.
- **In CNC Studio:** The craft check warns "face mill runs centred" when the contact arc is within 20° of symmetric. An offset of about D/15 or more clears it: D63 on 50 mm is flagged at Y3 and clears at Y4 (at Y5 the arc reaches about 72° on one side and 39° on the other). The check only counts a centred stretch at least 2 × D long, and its hint gives the largest offset that keeps the far edge covered by 1 mm, or a bigger cutter or two passes when that is under about D/15.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/cutter-path-and-chip-formation | https://www.sandvik.coromant.com/en-us/knowledge/milling/face-milling

## Roll the face mill into the cut, or halve the feed at entry
- **Rule:** Start beside the stock, at depth, and enter on a clockwise arc (G02 with a right-hand cutter in M03) that ends tangent to the pass line once the cutter is in the stock. If it has to go in straight, run 50 % of the feed until the cutter is fully engaged. The larger the entering angle, the more this matters; a 90° cutter needs it. Never plunge a face mill.
- **Why:** Rolling in keeps the exit chip at zero while the engagement grows. A straight entry hits the edges with the full arc at once, and a face mill cannot cut on its centre.
- **In CNC Studio:** This refines iteration2's "roll in and out" with the direction and the half-feed alternative. The craft check gives an error when a face mill goes straight down more than 0.2 mm into material.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/cutter-path-and-chip-formation | https://www.sandvik.coromant.com/en-us/knowledge/milling/face-milling | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Keep the face mill in the cut between passes
- **Rule:** On a face that takes several passes, step over with a short radial move or a loop at the end of each pass, without lifting and re-entering. Take about 70 % of D per pass, keep each pass to the left of its own strip's centre in its own feed direction, and roll around corners. Do not stop in the cut.
- **Why:** Every entry and exit is a shock and a chance of a thick exit chip. A continuous path keeps the load steady and saves time in the air.
- **In CNC Studio:** Join the passes with G02/G03 loops off the stock. The engagement report shows the feed spent in air, which grows with every lift and re-entry, and the craft check judges each pass for centring.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/face-milling | https://www.sandvik.coromant.com/en-us/knowledge/milling/cutter-path-and-chip-formation | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Halve the feed over holes and slots in the face
- **Rule:** Face before you drill or pocket. When a face already has holes, slots or gaps, program around them where you can, or run 50 % of the feed over the interrupted stretch.
- **Why:** At each interruption the inserts leave and re-enter the cut. The lower feed keeps the exit chip thin and softens the re-entry.
- **In CNC Studio:** Order one setup face, spot, drill, pocket. When a later operation faces over features an earlier one made (OP20 over OP10's holes), take the hole positions from the measured geometry and halve F over them.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/face-milling | https://www.sandvik.coromant.com/en-us/knowledge/milling/cutter-path-and-chip-formation

## Plan face passes for the thickest blank, finish at 0.5-1 mm
- **Rule:** Saw-cut blanks vary in thickness by a millimetre or more, so plan the roughing passes for the thickest blank: an air cut on a thin blank costs less than an overload on a thick one. Leave 0.5-1.0 mm for one finishing pass.
- **Why:** An unexpectedly deep cut can break the cutter or pull the part from the vise. A light, even last pass gives a flat face and a good finish.
- **In CNC Studio:** Put the real blank top in the stock line (e.g. `(STOCK X-50:50 Y-40:40 Z-20:1.5)` for 1.5 mm to face off), rough down to Z0.5, then finish at Z0. The engagement report gives ap per pass.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://www.sandvik.coromant.com/en-us/knowledge/milling/face-milling
