# Nose radius and wear offsets

## Choose the finishing feed from the surface finish and nose radius
- **Rule:** Theoretical Ra in µm (Sandvik, steel): R0.4: f 0.10 → 0.63, f 0.15 → 1.4, f 0.20 → 2.5; R0.8: f 0.15 → 0.7, f 0.20 → 1.25, f 0.25 → 2.25; R1.2: f 0.20 → 0.83. So Ra 1.6 allows about f 0.2 with R0.8 or f 0.15 with R0.4, and Ra 0.8 needs about f 0.1 with R0.4 or f 0.15 with R0.8. A wiper insert gives the same finish at twice the feed, in straight turning and facing. A higher cutting speed often improves the finish as well.
- **Why:** The turned surface is a row of nose-radius arcs one feed apart; their height grows roughly with the feed squared and falls with the radius, so a larger radius or a smaller feed gives a smoother surface.
- **In CNC Studio:** State the expected Ra in the summary. The default finishing feeds (0.1 mm/rev aluminium and stainless, 0.12 steel) give under about Ra 1 with R0.4; when the drawing only asks Ra 1.6 or 3.2, a higher finishing feed is fine (say that you raised it). Never go below 0.05 mm/rev: the craft check warns that the insert rubs there.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-achieve-good-component-quality-in-turning

## Finish every taper and radius with nose radius compensation
- **Rule:** Program the finished part contour at drawing size and turn on G42 for OD work cutting toward the chuck, G41 for ID work. Without compensation only moves parallel to X or Z come out right: on a 45° chamfer an imaginary-tip path leaves about 0.41 × R of material square to the chamfer (0.33 mm with R0.8), and arcs come out with the wrong radius. An inside corner radius smaller than the nose radius cannot be cut at all.
- **Why:** The control only knows the imaginary tip, where the X and Z touch-off lines cross; the real edge is an arc behind it, so angled and curved cuts land short. Compensation moves the nose centre one radius off the programmed line, and it is the preferred way because the program holds the drawing's sizes.
- **In CNC Studio:** G41/G42 use the R from the tool's TOOL line; without them the programmed point is the imaginary tip, as from a CAM post, and the measured geometry shows the chamfers and radii off. Finishing with compensation is also what lets the operator correct size with wear, as Filip's radial comp trick asks.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Approach and leave the contour in straight lines when nose comp changes
- **Rule:** Put G41/G42 on a straight G00 or G01 approach move that starts off the part, and cancel with G40 on a straight move away from it; never on G02/G03. Make the departure at least 2 × R on the diameter, since X is a diameter and the compensation a radius. Cancel before a tool change and before the end of the program (T..00 also cancels).
- **Why:** On the approach and departure the control moves between uncompensated and compensated positions, and these moves are not precisely controlled, so the tool must not touch the part during them; a departure shorter than twice the radius overcuts.
- **In CNC Studio:** Typical: `G00 G42 X20. Z2.` onto the start of the contour, the contour, then `G40 G00 X60.` well clear. The simulator warns on a tool change with compensation still active and on compensation with zero radius.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Set nose radius and tip direction in the geometry offset only
- **Rule:** Each compensated tool needs its insert's nose radius (R) and imaginary tip direction (T) in the offset table: tip 3 for an OD tool cutting toward the chuck, tip 2 for a boring bar cutting toward the chuck, tip 4 for an OD tool cutting toward the tailstock. Enter R and T in the geometry offset and leave them zero in the wear offset: most controls add the two, so a radius entered in both doubles.
- **Why:** The tip number tells the control on which side of the nose centre the touched-off tip lies; with a wrong tip number or a doubled radius the compensation goes the wrong way or too far.
- **In CNC Studio:** The tip direction follows from the tool type: TURN is tip 3, TURN with RIGHT is tip 4, BORE is tip 2; the radius is the R on the TOOL line, so give the insert's true radius (a CNMG 120408 is R0.8). Programs are exported without the TOOL comments, so add a plain comment with each tool's R and tip number for the operator's offset page.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf | https://www.mmsonline.com/columns/separating-the-use-of-geometry-and-wear-offsets

## Put G42 on the first profile block of G71 and G40 on the last
- **Rule:** With G71/G70, write the compensation inside the profile: the P block is `N10 G42 G00 X..` (an X move only, for type I), then the contour, and the Q block is `N20 G40 G00 X..` moving clear. G70 then finishes the compensated contour. Keep compensated profiles type I (X monotonic): with compensation a type II profile is hard to get accurate, because the tip direction would have to change during the cycle.
- **Why:** The P..Q blocks are the finished part path, and G70 executes them as written, compensation included; the roughing passes stop short of the path by the U/W allowance.
- **In CNC Studio:** The simulator applies G41/G42 found in the profile when G70 runs it, while G71 roughs to the uncompensated profile plus U and W; size U/W by the turning file's two-thirds rule so the compensated finishing pass still cuts a proper chip everywhere. A non-monotonic G71 profile gets the warning that its pockets are left for the finishing pass.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Correct a diameter with X wear, never with the program
- **Rule:** Measure the finished diameter and put the full diameter error, with opposite sign, into that tool's X wear: Ø25.04 measured on Ø25.00 → X wear -0.04; a bore at Ø20.96 for Ø21.00 → X wear +0.04. Aim at the middle of the tolerance band, not at a limit. The program keeps its mid-tolerance sizes.
- **Why:** The first part comes off a little off size from tool pressure and the touch-off, and later parts drift as the insert wears. The control adds the wear offset to the geometry offset, so one entry moves every X the tool cuts, and the proven program stays untouched.
- **In CNC Studio:** Set X wear (on the diameter) in the Tools tab, which plays the operator's wear page. `G10 P1 X-0.04` in a program also sets offset 1's wear (`U` adds to it), but a G10 line runs every cycle on the machine and overwrites or keeps adding to the operator's value, so use the Tools tab for corrections. The wear moves every move and cycle of the tools called with that offset (T0101 → offset 1), and the measured part moves with it. When the user reports a measured size, answer with the wear change and the amount.
- **Source:** https://www.mmsonline.com/columns/taking-full-advantage-of-geometry-and-wear-offsets | https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Correct a length with Z wear on the tool that cut only one of its faces
- **Rule:** A shoulder out of place in Z gets Z wear on the tool that finished it: a shoulder meant at 20.00 from the front face that measures 20.05 sits too far toward the chuck, so Z wear +0.05. Z wear moves every face that tool cuts, so a length between two faces cut by the same tool does not change; correct the tool that cut only one of them. If only one axis is off, change that axis's wear; if X and Z come out off by the same amount around a contour, the nose has worn round and radius wear is the correction.
- **Why:** X or Z wear shifts all of a tool's dimensions in that one axis. Wear concentrated on one side of the nose shows in one axis only; even wear around the nose shows in both.
- **In CNC Studio:** Z wear in the Tools tab (or `G10 P1 Z0.05`, `W` adds). Correct nose radius wear with X/Z wear, or change R on the TOOL line if the insert's real radius differs.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Keep the touch-off in geometry and the run's corrections in wear
- **Rule:** Geometry offsets hold the touch-off (program zero), wear offsets hold the sizing corrections of the run. Start every job with all wear offsets at zero; put the first part's correction from an imperfect touch-off into the geometry offset if you can, so wear starts the run at zero; when an insert is indexed or replaced, reset that tool's wear to zero (and trial-cut if the new edge may sit differently).
- **Why:** The control adds geometry and wear. If the initial correction sits in the wear offset, the operator must remember its value at every insert change; with it in the geometry, resetting wear to zero brings the tool back to where a new edge cut.
- **In CNC Studio:** There is no geometry offset table: the tool geometry comes from the tool table and the zero from the program and setup, so the Tools tab's wear columns are the only sizing offsets. Leave them at 0 for a new program, and tell the user to set a tool's wear back to 0 after an insert change.
- **Source:** https://www.mmsonline.com/columns/separating-the-use-of-geometry-and-wear-offsets | https://www.mmsonline.com/columns/taking-full-advantage-of-geometry-and-wear-offsets | https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Give a second critical diameter its own wear offset
- **Rule:** When one finishing tool cuts two diameters with tight or opposite tolerances (one +0.02/0, the other 0/-0.02), call a second wear offset for the second diameter: T0202 for the first, T0212 for the second. The first two digits pick the station and geometry offset, the last two the wear offset, so each diameter can be corrected without moving the other.
- **Why:** One wear offset shifts every diameter the tool cuts by the same amount, but deflection and wear are not the same on a slender diameter and a stiff one, and opposite tolerances want the tool nudged in opposite directions.
- **In CNC Studio:** `T0212` selects tool 2 with offset 12 and its wear; switch on a straight move clear of the part with compensation cancelled (G40) and re-apply G42 after. The Tools tab edits wear by the row's tool number: if there is a T12 row, set offset 12's wear there. Otherwise give it with `G10 P12 X.. (REMOVE ON MACHINE)` for the simulation only, and say so in the summary: the line goes out with the export, and on the machine it would overwrite the operator's wear every cycle (the operator sets offset 12 on the wear page).
- **Source:** https://forums.tormach.com/t/8l-tool-table-question/1302 | https://www.mmsonline.com/columns/separating-the-use-of-geometry-and-wear-offsets
