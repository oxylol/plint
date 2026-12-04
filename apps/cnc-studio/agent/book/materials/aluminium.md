# Aluminium

## Use sharp, polished uncoated or ZrN/TiB2/DLC tools in aluminium, never AlTiN
- **Rule:** In EN AW-6082 T6, EN AW-7075 T6 and other aluminium, use end mills and inserts with sharp, polished, positive edges: uncoated carbide, or a ZrN, TiB2 or amorphous diamond (DLC) coating; PCD-tipped inserts for long runs. Do not use AlTiN or AlTiN-nano coated cutters in aluminium.
- **Why:** The main wear problem in aluminium is built-up edge and smearing: metal sticks to the edge and leaves burrs and a poor finish, and tool life ends on burrs and finish rather than edge wear (Sandvik). Harvey Tool marks AlTiN as not recommended for aluminium alloys and recommends TiB2 because of its low affinity for aluminium, ZrN for the more abrasive non-ferrous alloys, and diamond for its thin, sharp edge.
- **In CNC Studio:** Put the choice in the tool's name, e.g. `(TOOL T1 FLAT D10 L30 Z3 "END MILL D10 3FL ALU ZRN")`, prefer library tools meant for aluminium, and say in the summary which coating you assumed.
- **Source:** https://www.harveytool.com/resources/tool-coatings | https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials

## Run aluminium fast: about 245-455 m/min wrought, 150-305 m/min cast
- **Rule:** With solid carbide end mills, wrought alloys (EN AW-6082 T6, EN AW-7075 T6, EN AW-2024) take 800-1500 SFM, about 245-455 m/min; cast alloys with more silicon (EN AC-AlSi7Mg0.3, EN AC-AlSi12) 500-1000 SFM, about 150-305 m/min. Within the spindle's rpm limit, work toward the top of the range rather than the bottom.
- **Why:** Sandvik notes that in aluminium a higher cutting speed generally improves the result without hurting tool life, and that soft, pure aluminium needs high speed so it does not stick; Harvey's speed table puts wrought alloys well above cast ones because the silicon in castings is abrasive.
- **In CNC Studio:** This refines system.md's aluminium default (mill Vc 300 m/min): 300 is a sound middle for 6082; use up to about 400 on small cutters when the user's spindle allows, and about 200-250 in cast alloy. S = Vc x 1000 / (pi x D), so a Ø6 at 400 m/min needs about S21200: check the user's spindle limit, clamp S to it and keep the chip load (next entry) by lowering F with it.
- **Source:** https://harveytool.com/resources/general-machining-guidelines | https://www.harveyperformance.com/in-the-loupe/aluminum-machining-guide/ | https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials

## Feed aluminium hard enough to cut a real chip
- **Rule:** Starting chip loads for carbide end mills in aluminium: about 0.05 mm/tooth at Ø6, 0.075 at Ø10, 0.10 at Ø12, 0.13 at Ø16 and 0.18 at Ø25 (Harvey: .002 in at 1/4 in up to .007 in at 1 in). With indexable face and shoulder mills, aim for a maximum chip thickness of 0.10-0.20 mm.
- **Why:** Sandvik gives hex 0.10-0.20 mm for aluminium and warns that values too low give burrs: a chip that is too thin smears instead of shearing.
- **In CNC Studio:** This refines system.md's fz 0.04-0.08 for aluminium: that range fits Ø6-Ø10; scale fz up with the diameter. The craft check calls a cut "rubbing" only below a mean chip of 0.005-0.02 mm (0.0015 x D), far below what aluminium wants, so passing it is not enough; at a small width of cut raise the feed for chip thinning (mill/feeds-speeds-chip-thinning).
- **Source:** https://harveytool.com/resources/general-machining-guidelines | https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials

## Use 2 or 3 flutes with a high helix in aluminium
- **Rule:** Mill aluminium with 2- or 3-flute end mills: 3 flutes for finishing and most roughing, 2 flutes where chip room matters most; a 35-40 degree helix for conventional roughing and slotting, 45 degrees for finishing and high-efficiency milling; a 3-flute chipbreaker rougher for heavy removal. Keep 4-plus-flute steel cutters out of aluminium pockets and slots.
- **Why:** Every extra flute shrinks the chip gullets, and at aluminium's speeds and feeds chips that do not get out are recut, weld to the edge and break tools (Harvey); chipbreaker flutes make smaller chips.
- **In CNC Studio:** Give the flute count in the TOOL comment (`Z2` or `Z3`): F = S x fz x z and the chip-thickness check use it, and a FLAT without it is taken as z3, which matches system.md's z = 3 for aluminium cutters. In a slot of 0.5 x D or deeper, a Z2 tool with its feed worked out from z = 2 is the safer choice.
- **Source:** https://www.harveyperformance.com/in-the-loupe/aluminum-machining-guide/

## Always use cutting fluid in aluminium
- **Rule:** Run flood coolant in aluminium, unlike most milling: Sandvik gives an emulsion of about 5 % for alloys under 8 % Si, 10 % for 8-12 % Si and 15 % above 12 % Si. On the lathe the fluid is mainly there to carry the chips away.
- **Why:** Fluid stops aluminium smearing onto the edge, improves the surface and clears chips that would otherwise be dragged round and scratch the part.
- **In CNC Studio:** Keep `M08` on the G43 approach of every aluminium tool, as system.md's tool block does: it matters for the exported program. Do not drop M08 in aluminium the way you may when roughing steel or stainless dry with inserts (materials/steels, materials/stainless).
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-do-turning-in-different-materials

## Watch the silicon: cast aluminium wears tools, PCD above about 12 % Si
- **Rule:** Know or ask the alloy: wrought EN AW alloys (6082, 7075, 5083) are low in silicon; cast alloys such as EN AC-AlSi7Mg0.3, EN AC-AlSi9Cu3 and EN AC-AlSi12 carry about 7-13 % Si. Fine-grain uncoated carbide is fine below about 7-8 % Si; above that use PCD (or a diamond-coated cutter), and for over-eutectic alloys above 12-13 % Si PCD is the only practical choice. Run castings at the lower speed range.
- **Why:** Sandvik: aluminium's machinability depends mostly on its Si content; over-eutectic aluminium is very abrasive and carbide tool life drops sharply above 13 % Si.
- **In CNC Studio:** The simulator cuts every aluminium the same; the difference is in your tool and S. When the user names a casting ("gjuten", "AlSi", a cast housing), choose a PCD or diamond-coated cutter and Vc of about 150-300, record it in the brief as your choice and say so in the summary.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/materials/workpiece-materials | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-do-turning-in-different-materials | https://www.sandvik.coromant.com/en-gb/tools/inserts-grades/insert-grade-information/milling-inserts-grades/milling-inserts-grades-non-ferrous-materia

## Soft, pure aluminium sticks: sharpest edges and high speed
- **Rule:** Pure and soft aluminium such as EN AW-1050A is sticky: use the sharpest positive tools, high Vc and plenty of fluid, and keep a normal chip load on finishing passes instead of a light skim. Alloyed grades (6082, 7075) form chips more easily.
- **Why:** Sandvik: pure aluminium is sticky and needs sharp edges and high cutting speeds; alloyed aluminium gives relatively easy chip control. A thin skim with a sticky material is where smearing and built-up edge start.
- **In CNC Studio:** Not a separate material in the simulator. When the user says "ren aluminium" or 1050, keep the aluminium cutting speed high and the finishing chip load at the values in "Feed aluminium hard enough to cut a real chip", and mention the sticking risk in the summary.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/materials/workpiece-materials | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-do-turning-in-different-materials
