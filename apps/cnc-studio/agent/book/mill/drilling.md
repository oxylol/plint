# Drilling

## Spot first, with an angle that suits the drill
- **Rule:** Spot every hole you make with a twist drill. Two proven pairs: a spot equal to or a little flatter than the drill point (e.g. a 140-142° spot before a 140° carbide drill), so the drill lands on its point; or a 90° spot before a 118° or 135° HSS drill, which lands on its corners in the cone and leaves a chamfer in the same go. With carbide drills, a short pilot drill can replace the spot.
- **Why:** The spot stops the drill from walking as it enters and fixes the position. What matters is that the drill meets the cone concentrically.
- **In CNC Studio:** `(TOOL T2 SPOT D10 A90 "SPOT D10")` with `G81`, or `G82 P200` (P in ms). To use the spot as the chamfer, take it to half the chamfer diameter for 90°: M6 tap drill Ø5.0 with a 0.5 chamfer gives Ø6.0, so Z-3.0. iteration2 chamfers last; the spot chamfer is the one-tool alternative.
- **Source:** https://www.harveyperformance.com/in-the-loupe/cnc-hole-types-and-drilling-operations/ | https://www.pmpa.org/cribsheet-twist-drills-for-success/

## Pick the point angle for the material and count it in the depth
- **Rule:** Point angle: 118-120° for soft, gummy materials; 135° for aluminium (EN AW-6082) and stainless (1.4301/304); 140° for steels (S355, C45). Helix: high (34-38°) for aluminium, plastics and deep holes, low for brass, cast iron and hardened steel. Use internal coolant beyond about 4 × D. The program drives the drill tip, so the point adds D/2 ÷ tan(A/2) to the depth: 0.30 × D at 118°, 0.21 × D at 135°, 0.18 × D at 140°.
- **Why:** A flatter point centres better and needs less push in hard steel; the helix decides how well long chips are lifted out. The point length decides whether a blind hole has its full diameter where the drawing needs it.
- **In CNC Studio:** `(TOOL T3 DRILL D6.8 A135 L40 "DRILL 6.8")`; A sets the point the simulator cuts (default A118). This extends system.md's "0.3 × D for 118°" to other angles; through holes still get about 1 mm more.
- **Source:** https://www.harveyperformance.com/in-the-loupe/10-cnc-drill-geometries-every-machinist-must-know/

## Peck only where the chips need it
- **Rule:** Drill in one go (G81) while the chips clear, with an HSS drill to about 3-4 × D. Use G73 (short retract, breaks the chip) when the chips string or the hole is deeper. Keep G83 (full retract) for deep holes with outside coolant, where chips pack. HSS starting pecks: first about 3.5 × D, then 2 × D, then 1-1.5 × D.
- **Why:** Every full retract costs time and re-enters a hot hole. A deep hole with packed chips breaks the drill. G73 breaks the chip without leaving the hole.
- **In CNC Studio:** G73 and G83 here take one fixed Q counted from the R plane (no I/J/K for shrinking pecks), so keep R 1-2 mm above the surface and choose Q of about 1-1.5 × D for a deep hole (Q8 for a Ø6.8 drill 40 mm deep). G73 backs off 0.5 mm. G83 without Q gives the warning "no Q peck depth". The cycle time shows what the retracts cost.
- **Source:** https://www.pmpa.org/cribsheet-twist-drills-for-success/ | https://www.iscar.com/Catalogs/Publication/english_1/Drilling_Handbook/Drilling_Handbook_flipview/files/basic-html/page37.html

## Long holes: pilot first, enter slowly, drill without pecking
- **Rule:** For holes deeper than about 8 × D, drill a pilot first with a short drill of the same diameter (0.01-0.03 mm larger), at least 3 × D deep. Enter it with the long drill at low speed (200-300 rpm, about 1000 mm/min, coolant off), stop 2 mm above the pilot's bottom, switch on coolant and full speed, and drill to depth without pecking (carbide drill with internal coolant). Halve the feed through cross holes and at the exit, and slow the spindle again before retracting.
- **Why:** A long drill at full speed outside a hole whips and breaks, and one that starts in solid runs off. The pilot guides it straight.
- **In CNC Studio:** Two tools, e.g. `(TOOL T4 DRILL D6 L30 "PILOT D6")` to 3 × D, then `(TOOL T5 DRILL D6 L80 "DRILL D6 LONG")` with `S250` and `G01 Z… F1000.` to 2 mm above the pilot bottom, then the full S and F. The simulator checks the reach (shank and holder) but not run-out, so say in the summary that the slow entry is for the real machine.
- **Source:** https://cuttingtools.ceratizit.com/in/en/machining-know-how/drilling/advisor/strategy-for-producing-deep-holes.html | https://www.harveyperformance.com/in-the-loupe/cnc-hole-types-and-drilling-operations/

## Mill a flat before drilling a sloped or curved face
- **Rule:** A solid carbide drill tolerates up to 10° of slope at about 30 % of the feed until the full diameter is in; steeper, mill a flat first. Convex faces need a radius over 4 × D and concave over 15 × D, at reduced feed; tighter, flatten first. Where holes cross, drill the larger one first and cross the existing hole at about 25 % of the feed.
- **Why:** On a slope one lip cuts before the other; the side force bends the drill and the hole runs off.
- **In CNC Studio:** Spot-face with an end mill to the flat's depth, then spot and drill from the flat. On a rotary setup (`(ROTARY A)`), index so the drill is square to the face. The measured geometry shows the flat. A blind drilled hole (cone bottom) may be missing from the feature list, so check its depth with an inspect_part section.
- **Source:** https://sandvik.coromant.com/en-gb/knowledge/drilling/irregular-surface-drilling
