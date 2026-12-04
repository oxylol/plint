# Feeds, speeds and chip thinning

## Raise the feed per tooth when the width of cut is under half the diameter
- **Rule:** Catalogue feeds per tooth assume a width of cut ae of at least half the cutter diameter D. Below that the chip is thinner than fz; to keep the intended maximum chip hex, program fz = hex x D / (2 x sqrt(D x ae - ae^2)) for a 90 degree end mill. Factors on the catalogue fz: ae 50 % x1.0, 25 % x1.15, 10 % x1.67, 5 % x2.3, 2 % x3.6.
- **Why:** A chip thinner than intended makes the edge rub instead of cut: poor finish, heat, premature wear and wasted cycle time (Harvey Tool); keeping the chip thickness constant across widths of cut is the aim (Sandvik's fz formula for ae < D/2).
- **In CNC Studio:** This refines iteration2.md's Rubbing rule. The craft check judges the mean chip hm, about a third of fz at 10 % ae, against a floor of 0.0015 x D (0.005-0.02 mm); the catalogue rule above keeps the maximum chip, 0.6 x fz at 10 % ae. Read ae % from the report's engagement, apply the factor to finishing passes and to adaptive roughing at small ae, and name the factor in the brief.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/machining-formulas-definitions/milling-formulas-definitions | https://www.harveyperformance.com/in-the-loupe/combat-chip-thinning/

## Base the speed of ball-nose cuts on the effective diameter
- **Rule:** A ball-nose cutter at a shallow depth cuts on a smaller diameter, De = 2 x sqrt(ap x (D - ap)): compute rpm from De, not D. Sandvik's example: D10 at ap 2 mm has De 8 mm, so 300 m/min needs n = 11 940 rpm. Where possible tilt the tool or the part 10-15 degrees so the ball's centre, where the cutting speed is zero, leaves the cut.
- **Why:** At shallow depths the real cutting speed is much lower than one worked out on the nominal diameter, and at the centre of the ball it is zero, so the tip rubs and the finish suffers (Sandvik).
- **In CNC Studio:** A BALL D6 at ap 0.3 mm cuts on De = 2 x sqrt(0.3 x 5.7) = 2.6 mm: think of speed and chip at 2.6, not 6, within the spindle limit (see the spindle-limit entry). The craft check already flags a ball tip finishing a floor (iteration2.md: use a flat or bull mill there). With a rotary table, `(ROTARY A)` and an index of 10-15 degrees tilts the part in the simulator too (mill/rotary).
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/profile-milling

## Lower the centre feed on inside arcs, raise it on outside arcs
- **Rule:** The programmed feed moves the tool centre, but the chip is made at the periphery. On circular paths set the centre feed to vf = vf_edge x (Dm - Dc) / Dm inside (bores, inside corners) and vf_edge x (Dm + Dc) / Dm outside, with Dm the diameter of the arc being cut and Dc the cutter diameter. A D10 cutter milling a D20 bore: centre feed = 0.5 x the straight-line feed.
- **Why:** Inside an arc the periphery travels farther than the centre, so at an unchanged F the chip gets thicker and the engagement grows: overload, chatter and broken tools in small bores and tight corners; outside an arc the chip gets thinner (Sandvik's circular-interpolation formulas).
- **In CNC Studio:** F on G02/G03 is the tool-centre feed in the simulator as on the machine, and the craft check computes the chip from it, so it understates the chip on inside arcs. Put the reduced F on inside-arc and helical-entry blocks and restore it after; the engagement shows ae and the contact arc growing in inside corners.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/machining-formulas-definitions/milling-formulas-definitions

## Keep the chip load when the spindle cannot reach the speed
- **Rule:** When the calculated rpm is above the machine's or the cutter's maximum, run at the maximum and compute the feed from the rpm actually used, F = n x fz x z; never keep an F worked out for the higher rpm.
- **Why:** The feed per tooth, not the table feed, sets the chip; at a capped rpm the old F gives a chip thicker by the ratio of the two speeds and breaks small cutters. Sandvik also tells you to check the cutter's maximum rpm at aluminium's high speeds.
- **In CNC Studio:** This refines system.md's cutting-data defaults, which assume the spindle reaches S = Vc x 1000 / (pi x D): a D6 at Vc 300 needs S15900. The simulation silently caps S at Settings, "Max spindle (rpm)", 4000 by default, and that setting is not in the simulator state; cycle time and the craft check then use the capped rpm. Use the user's real maximum when known (from the user or a program comment such as `(S12000 = SPINDLE MAX)`), otherwise say what you assumed. Example, D6 z3 fz 0.05 at 4000 rpm: F = 4000 x 0.05 x 3 = 600, not 2385.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/machining-formulas-definitions/milling-formulas-definitions | https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials

## A lead angle thins the chip too: fz = hex / sin(kr)
- **Rule:** With an entering angle kr below 90 degrees the chip is thinner than fz: hex = fz x sin(kr). To keep the same chip multiply fz by 1/sin(kr): a 45 degree face mill x1.41, a 10 degree high-feed cutter x5.8; round inserts thin the chip the same way at shallow depths. Combine it with the width-of-cut factor when ae is also small.
- **Why:** The chip is spread along a longer edge; a 45 degree face mill fed at a 90 degree cutter's fz cuts a chip of 70 % of it, which rubs and wears (Sandvik's fz formulas carry sin kr).
- **In CNC Studio:** A FACE tool is modelled flat-bottomed and the chip check uses only ae and the contact arc, not kr, so for a 45 degree face mill the real chip is about 0.7 x what the check computes. Take fz from the catalogue for the lead angle, put the angle in the tool's name (e.g. `"FACE MILL D50 45DEG"`), and say so. Face-mill position and passes: mill/face-milling.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/machining-formulas-definitions/milling-formulas-definitions | https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration

## Cutting speed decides tool life: raise it last when going faster
- **Rule:** Of the cutting data, the cutting speed Vc has the largest effect on tool life; in milling the width of cut ae comes next, then feed and depth. To remove metal faster raise the depth, width or fz before Vc; when tools wear too fast lower Vc first; and change one parameter at a time.
- **Why:** Sandvik ranks vc first for tool life in milling (followed by ae) and in boring (followed by feed, then depth), and its troubleshooting advice is to change only one parameter at a time so the cause stays clear.
- **In CNC Studio:** system.md's cutting-data table is a mid-range start, not a limit. When you change a value for tool life or cycle time, change one at a time, record it as a [claude] item in the brief with the reason, and leave Vc for last when the aim is a shorter cycle (the report's cycle time and removal rate show the gain).
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials | https://www.sandvik.coromant.com/en-gb/knowledge/boring/how-to-apply-boring | https://www.sandvik.coromant.com/en-us/knowledge/reaming/troubleshooting-reaming
