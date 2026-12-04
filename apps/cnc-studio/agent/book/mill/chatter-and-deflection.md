# Chatter and deflection

## Keep stick-out as short as the part allows
- **Rule:** Clamp the cutter with the least stick-out that reaches the deepest cut plus clearance for the holder. Deflection grows with the cube of the overhang: twice the stick-out gives 8 x the deflection under the same load (an end mill bending 0.2 mm bends 1.6 mm).
- **Why:** The cutter is a cantilever: a long one bends away from the wall (taper, size error), vibrates and shortens tool life, and the less shank is gripped the more it can set up harmonics that break it (Mitsubishi Materials, Harvey Tool).
- **In CNC Studio:** The TOOL comment also takes `SL` (stick-out, tip to holder face) and `HD` (holder diameter), e.g. `(TOOL T1 FLAT D10 L22 SL35 HD32 Z3 "END MILL D10")`; without SL the simulator assumes the flute length + max(15, 1.5 x D). Material reaching the holder is an error and a holder hitting the vise jaws a collision, so the report tells you when SL is too short: pick the shortest that passes. A long tool is a risk you state in the summary.
- **Source:** https://www.mmc-carbide.com/permanent/courses/70/length-of-cut.html | https://www.harveyperformance.com/in-the-loupe/tool-deflection-remedies/

## Pick the shortest flute and the largest diameter that fit
- **Rule:** Choose a flute length only slightly longer than the depth cut in one pass, and the largest diameter the feature allows; for deep features beyond about 3 x D prefer a necked (reduced-neck) tool with a short flute to a long-flute cutter.
- **Why:** Rigidity comes from the core: a shorter flute leaves more core and lasts longer, while flute length that is not needed only adds overhang and deflection (Harvey Tool, Mitsubishi Materials). A necked tool reaches deep while keeping the stiff short flute (Harvey's thin-wall guide: necked tools reach beyond 3 x D).
- **In CNC Studio:** `L` in the TOOL comment is the flute length, and cutting deeper than L is a shank-rub warning: set L to what the tool really has, and split the depth or pick a longer tool when the warning shows. This is iteration2.md's Tools rule (the largest tool that fits the smallest inside radius, the shortest whose flutes suffice) with the reason behind it.
- **Source:** https://www.harveyperformance.com/in-the-loupe/tool-deflection-remedies/ | https://www.mmc-carbide.com/permanent/courses/70/length-of-cut.html | https://www.harveyperformance.com/in-the-loupe/thin-wall-milling-accuracy/

## Past 4 x D overhang, cut narrow and no deeper than the diameter
- **Rule:** Vibration becomes likely once the tool overhang passes about 4 x D. Then keep the width of cut ae at or below 25 % of D and the axial depth ap at or below 1 x D, reduce ap first when it still vibrates, program large corner radii with a lower feed, and beyond that use a damped tool or a larger adapter.
- **Why:** A narrow cut keeps the radial force, which bends the tool, low; full-width cuts with long tools are the classic chatter case (Sandvik's vibration guide and milling troubleshooting).
- **In CNC Studio:** Every report gives each tool's engagement, ae in mm and % of D with the contact arc and ap, and `inspect_part` "engagement" lists it line by line. With SL above 4 x D, size stepover and depth so ae stays at or under 25 % and ap at or under D, raise the feed for chip thinning (mill/feeds-speeds-chip-thinning) and say so. This puts numbers on iteration2.md's Stability rule.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration | https://www.sandvik.coromant.com/en-gb/knowledge/milling/troubleshooting-milling

## Change the spindle speed to get out of chatter
- **Rule:** When a cut that should be stable chatters, try a different spindle speed first, in small steps up and down (Sandvik: a change of about 50 rpm can move a cut from unstable to stable); then reduce ap, use a coarser or differential-pitch cutter, and raise fz if the chip is so thin that the edge rubs.
- **Why:** Stability depends on spindle speed: chatter is a resonance between the tooth-passing frequency and the tool, holder or part, and a small speed change moves the tooth frequency off it; a chip too thin makes the edge rub and vibrate on its own (Sandvik).
- **In CNC Studio:** Only the craft checks for rubbing and a centred face mill point at causes of chatter. When the user reports chatter on the machine, propose a speed step and then the engagement changes above, and keep the feed per tooth when S changes (F = S x fz x z).
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration | https://www.sandvik.coromant.com/en-gb/knowledge/milling/troubleshooting-milling

## Use variable-helix or variable-pitch cutters where chatter is likely
- **Rule:** For long reach, thin walls and tough materials (stainless, titanium, superalloys) choose end mills with a variable helix or unequal (differential) flute spacing; a standard constant-helix cutter is enough for easy materials on a rigid setup.
- **Why:** With unequal spacing or helix the edges enter the material at different intervals, so the cutting forces do not line up and a vibration cannot build up at one frequency; Sandvik's remedy list for vibration includes a coarse and/or differential pitch.
- **In CNC Studio:** Put helix and pitch in the tool's name, e.g. `(TOOL T2 FLAT D10 L25 Z4 "END MILL D10 4FL VAR HELIX")`, and give the flute count with `Z` so the chip check and F = S x fz x z use the right number.
- **Source:** https://productivity.com/blog/variable-helix-end-mills/ | https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration

## Hold solid carbide in hydraulic or shrink-fit chucks
- **Rule:** For solid carbide end mills, drills and reamers use a high-precision hydraulic or a shrink-fit chuck first and an ER collet second; Weldon side-lock holders suit indexable cutters (pull-out security, but poor run-out); taps go in a synchronised tapping chuck.
- **Why:** Run-out makes one edge do most of the work, which raises vibration and wear; Sandvik rates hydraulic and shrink-fit chucks best for run-out and grip, ER collets below them and Weldon lowest on run-out, and shrink fit also gives very good accessibility (a slim nose that reaches closer to walls).
- **In CNC Studio:** Holders matter in the simulator only by size: give a slim holder's diameter with `HD` (e.g. HD25 for a shrink-fit chuck instead of the default of at least 32) when a wall or the vise limits the stick-out, and name the holder in the tool's name so the operator mounts the right one.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/machine-tooling-solutions/tooling-considerations/chuck-selection

## Machine thin walls in steps, alternating sides
- **Rule:** Mill a thin wall in axial steps from the top down, taking each step on both sides before going deeper so the material below still supports the wall; reduce the radial cut as the support disappears, make the final passes very light, and use the largest diameter, a necked tool and light step-downs to keep the wall from tapering.
- **Why:** A wall cut to full depth on one side first flexes away from the cutter in the later passes: chatter, taper and a poor finish (Harvey Tool); Sandvik also advises against cutting where the workpiece is poorly supported.
- **In CNC Studio:** Program the wall as Z levels that alternate sides (a Macro B loop keeps it short), finish each level lightly, and check the wall thickness in the measured geometry. Name the risk and the stepping you chose in the summary.
- **Source:** https://www.harveyperformance.com/in-the-loupe/thin-wall-milling-accuracy/ | https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration
