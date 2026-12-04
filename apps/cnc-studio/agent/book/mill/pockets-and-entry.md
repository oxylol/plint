# Pockets and entry

## Helix into a pocket in a bore of 1.2 to 2 tool diameters
- **Rule:** Enter a closed pocket on a helix (circular ramp) whose bore is over 110-120 % of the tool diameter and under 2 × D, so no core is left standing in the middle. With M03, run it counter-clockwise (G03) for down-milling. Prefer it to a straight zig-zag ramp, which is a full-width slot.
- **Why:** A circular ramp has a small radial cut, pure down-milling and room for chips. With a bore close to D the chips cannot get out; above 2 × D a free core remains that can break loose.
- **In CNC Studio:** E.g. D10 at the pocket centre, path radius 3 (bore Ø16): `G00 X3. Y0`, `Z1.`, then `G03 X3. Y0 I-3. J0 Z-1.` repeated down to depth (1 mm per turn, about 3° on that circle), then one flat full turn at depth. The engagement report shows ae and the contact arc on the helix. A bore of 2 × D or more shows up as an island in the measured geometry.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-holes-cavities-pockets/ramping | https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Ramp at 3-10° in aluminium and 1-3° in steel
- **Rule:** Starting ramp angles for solid end mills: 3-10° in soft and non-ferrous materials (EN AW-6082, brass), 1-3° in steels and hard materials (S355, C45, 1.4301). Corner-radius end mills ramp better than sharp ones. A straight (linear) ramp cuts a full slot: run it at about 75 % of the feed and keep the lower feed for one tool diameter after reaching depth.
- **Why:** Ramping loads the tool in torsion, and the chips must clear from under the end. A steeper ramp is faster but chokes. A linear ramp engages the full width and makes long chips.
- **In CNC Studio:** This refines system.md's "G01 ramps at 2-5°": 2-5° is a safe middle in aluminium, which takes up to about 10°; steel and stainless stay at 1-3°. A ramp drops length × tan(angle): 3° over 20 mm is 1.05 mm. On a linear ramp the engagement report shows ae at 100 % of Ø.
- **Source:** https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf | https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-holes-cavities-pockets/ramping

## Pre-drill to full depth when the tool cannot ramp
- **Rule:** When an end mill cannot ramp (no room for a helix, deep narrow pocket, not centre-cutting), drill a start hole to full pocket depth first. A hole 5-10 % larger than the end mill is the safest; a pilot of at least 50 % of the tool diameter lets a centre-cutting end mill go down. A straight plunge with an end mill is the last resort.
- **Why:** A flat end plunging into solid packs chips under the tool with high pressure, and the result is a matter of luck. Dropped into a hole, the end mill starts cutting with its side.
- **In CNC Studio:** E.g. a Ø11 drill (G81 or G83 to pocket depth plus the point) at the pocket's start point, then the D10 feeds down in the hole and steps out. Record the drill as the entry strategy in the brief.
- **Source:** https://cdn.shopify.com/s/files/1/0612/0733/files/Milling-_Types_of_Tool_Entry.pdf | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Finish pocket corners with a tool smaller than the corner
- **Rule:** For roughing, a corner radius equal to the tool radius (50 % of D) is fine. For finishing, pick a tool no larger than 1.5 × the corner radius and cut the corner as an arc. Where the tool radius equals the corner radius at a 90° turn, cut the feed by 30-50 %, or finish the corners with a smaller tool.
- **Why:** In a corner the engagement arc jumps. With the tool the same size as the corner it wraps the corner and chatters, deflects or chips.
- **In CNC Studio:** E.g. R5 drawn corners: rough with a D10, finish with a D6 (the rule allows at most 1.5 × 5 = D7.5; a D6 leaves a tool-centre arc of R2 in each corner). The engagement report shows the arc jump in corners; inspect_part "engagement" lists it line by line.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/milling-inside-corners | https://cdn.shopify.com/s/files/1/0612/0733/files/Milling-_Corner_Engagement.pdf

## Spiral out from the centre, leave an even allowance, finish separately
- **Rule:** Rough a pocket from the centre outward in a counter-clockwise spiral (climb milling all the way with M03), and leave the same allowance on every wall and on the floor: 2-5 % of D on the walls. Finish the floor with a flat or bull-nose end mill, and the walls counter-clockwise with G41 and an arc lead-in from inside the pocket. Lower the feed where the tool touches wall and floor at once.
- **Why:** The outward spiral keeps the tool climb cutting, and an even allowance gives the finishing pass constant pressure, so the size comes out true.
- **In CNC Studio:** E.g. a D10: loops 40-60 % of D apart (system.md), the last one 0.3 mm from the walls and 0.2 mm above the floor, then the finishing passes. The measured geometry lists the pocket's size, depth and corner radii. The craft check flags a ball mill finishing a floor with its tip.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf
