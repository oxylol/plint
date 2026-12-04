# Boring and drilling on the lathe

## Drill on the axis at a fixed rpm
- **Rule:** Drill on centre in G97 with the rpm worked out for the drill's diameter (S = Vc × 1000 / (π × D)), not in G96: at X0 constant surface speed asks for an infinite rpm, so the spindle runs at the G50 limit, far too fast for the drill. Go back to G96 for the next turning tool. Haas puts a G97 with an rpm at the start and the end of every tool for safety.
- **Why:** Surface speed is computed from the tool's distance to the axis; a drill on the axis has none, so G96 has nothing sensible to hold.
- **In CNC Studio:** E.g. a Ø10 HSS-Co drill in aluminium: Vc 60 → `G97 S1910 M03`, F0.15 (cutting data defaults), then `G74 R1.` / `G74 Z-25. Q5000 F0.15`. With G96 left on, the simulator does what the machine does and runs the drill at the G50 limit (4000 rpm without one).
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Peck deep holes with G74 and keep the drill short
- **Rule:** In holes deeper than about 3 × D, peck to break and clear the chips, or use a drill with internal coolant (Sandvik prefers internal coolant beyond 3 × D). Drill dry only in short-chipping materials and no deeper than 3 × D, never in stainless. An interrupted, uneven sound means the chips are jamming. Use the shortest drill that reaches, in a rigid holder with little run-out.
- **Why:** Chips pack into the flutes as the hole deepens; packed chips scratch the hole, overheat the drill and break it.
- **In CNC Studio:** `G74 R1.` (retract after each peck) / `G74 Z(depth) Q(peck in µm) F..`, the drill at X0 (DRILL tools sit on centre); Haas's example pecks 0.1 in with a ½ in drill. Drill depth as on the mill: the full diameter plus the point (0.3 × D for 118°), plus 1 mm through. A drill has a fixed length L, so pick one long enough.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/drilling/drilling-tips | https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20SL-10%20Programming%20Workbook.pdf

## Line a stationary drill up with the spindle axis
- **Rule:** A drill in the turret must sit on the spindle axis and parallel to it; check with a dial indicator and a test bar. A misaligned drill makes holes oversize, undersize or funnel-shaped. If the hole size changes with the feed, the turret is deflecting: mount the drill close to the turret's centre and lower the feed (raise the cutting speed to keep the rate, it adds no feed force). On indexable drills the centre core should come out 0.05-0.15 mm.
- **Why:** The workpiece turns around the spindle axis, so any offset or tilt of the drill turns directly into hole size and shape error, and the feed force pushes a weak turret aside.
- **In CNC Studio:** The simulator drills exactly on X0 at the nominal diameter. When a drilled hole's size matters, bore or ream it to size afterwards, or name the alignment check as a setup note.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/drilling/non-rotating-drilling

## Use the thickest boring bar that leaves room for chips, at the shortest overhang
- **Rule:** Pick the largest bar that still leaves room for the chips to get out (Sandvik: about an 80 mm bar in a 100 mm bore). Maximum overhang for turning: steel bar 4 × bar diameter, carbide 6 ×, steel dampened 10 ×, carbide-reinforced dampened 14 ×; for grooving and threading 3, 5, 5 and 7 ×. Clamp at least 4 × the bar diameter (6 × for bars over 200 mm long), in a holder that encloses the bar.
- **Why:** A bar's deflection rises steeply with overhang and falls steeply with diameter; a bar that fills the bore leaves the chips nowhere to go.
- **In CNC Studio:** `(TOOL T6 BORE R0.4 A55 BAR16 "BORING BAR")`: BAR is the bar diameter. The simulator reports holder interference when the bar touches the bore, so drill or rough the hole above the bar diameter first, but it does not judge overhang: check depth ÷ BAR yourself (a Ø16 steel bar bores up to about 64 mm deep).
- **Source:** https://www.sandvik.coromant.com/en-gb/turning-appl-guide | https://sandvik.coromant.com/en-gb/knowledge/general-turning/tool-set-up

## Bore with a small nose radius, a 90° entering angle and a cut deeper than the radius
- **Rule:** In internal turning keep the entering angle close to 90° and never under 75°, use the smallest nose radius that gives the finish, cut deeper than the nose radius (if the cut must be shallower, a 45° entering angle does as well) and feed at least 25 % of the nose radius.
- **Why:** Every radial force bends the bar away from the wall; a large nose radius or a small entering angle raises it, and a cut that is too light or too thin rubs and chatters.
- **In CNC Studio:** With the library's T6 (BORE R0.4, 55°) that means at least 0.4 mm per side and F0.1 or more for the finishing pass: in G71 for a bore the allowance is negative, e.g. `U-0.8`, and the finish runs with G41. This is stricter than the craft check, which only flags a depth of cut below a quarter of the nose radius and a feed below 0.05 mm/rev.
- **Source:** https://www.sandvik.coromant.com/en-gb/turning-appl-guide | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-achieve-good-component-quality-in-turning

## When a boring bar chatters, raise the feed first
- **Rule:** Remedies for a vibrating bar, in order: raise the feed; then raise the cutting speed; then a smaller nose radius or a lighter, positive geometry; then a shorter overhang or a stiffer bar (carbide or dampened). No wiper inserts for internal work with long overhang. Large depth and feed together also increase the deflection.
- **Why:** A thicker chip damps the bar and the edge cuts instead of skating, which is why feed comes first; wipers raise the radial force that a long bar cannot take.
- **In CNC Studio:** When the user reports chatter in a bore, change F and S in that tool's section with edit_program, say why, and propose a larger or carbide bar (BAR..) if the bore allows one.
- **Source:** https://www.sandvik.coromant.com/en-gb/turning-appl-guide | https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-achieve-good-component-quality-in-turning
