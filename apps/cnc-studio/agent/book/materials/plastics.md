# Plastics

## Cut plastics with sharp, high-clearance tools and climb milling
- **Rule:** For POM-C, PA6, PE, PEEK and other engineering plastics use sharp, smooth tools with generous clearance (relief 5-15 degrees, rake 0-15 degrees), end mills with few flutes (2-3) and a high helix, climb milling, and a feed as high as the finish allows. HSS or uncoated carbide suits unfilled grades (carbide is stiffer); glass- or carbon-filled grades need carbide or PCD/diamond.
- **Why:** Plastics conduct heat poorly and melt at low temperatures, so only the edge may touch the material and the chips must leave at once; MCG shows climb milling giving a smaller chip break, less heat and a better finish than conventional milling.
- **In CNC Studio:** Program contours climb (G41 or clockwise outside), system.md's default, and give the cutter `Z2` or `Z3` in its TOOL comment. Amorphous diamond is the coating to name for abrasive plastics (Harvey). The rubbing check applies, so do not finish with a thin skim.
- **Source:** https://www.mcam.com/mam/41701/MCG-Machinist-Toolkit-A4-EU-metric.pdf | https://www.harveytool.com/resources/tool-coatings

## Plastics cutting data: POM and PA 200-400 m/min, PEEK 150-300, filled grades 75-150
- **Rule:** MCG's milling ranges: PA and UHMW-PE 200-500 m/min, POM and POM-C 200-400, unfilled PEEK and PET-P 150-300, PC, PSU and PEI 200-400, glass- or carbon-filled PEEK, PA66 GF30 and PPS 75-150 m/min, with feed per tooth up to 0.5 mm (0.4 for PEEK, 0.3 for filled grades). Turning: 200-500 m/min for POM and PA, 100-200 for filled grades, f 0.05-0.5 mm/rev. Drilling: 50-100 m/min (50-80 for PEEK and filled grades), f 0.1-0.3 mm/rev.
- **Why:** In soft plastics like PA and UHMW-PE a high feed and speed throws the chips away from the tool before they build up or wrap round it; fillers are abrasive and need the lower speeds and harder tools.
- **In CNC Studio:** This refines system.md's POM/plastic row (mill Vc 400 with fz 0.08-0.15, drill Vc 50 with f 0.15, lathe Vc 300): those values sit inside MCG's ranges for POM and PA. For PEEK use about Vc 200, for glass-filled grades about 100, and say which plastic you assumed; fz above 0.15 is allowed in plastics when the tool and finish permit.
- **Source:** https://www.mcam.com/mam/41701/MCG-Machinist-Toolkit-A4-EU-metric.pdf

## Cool plastics with air; liquid only for drilling and parting off
- **Rule:** Mill and turn most plastics dry, with an air blast or a vacuum to take the chips away; use coolant for drilling and parting off, and a non-aromatic, water-soluble coolant when the finish or tolerance needs it. Never use mineral-oil cutting fluids on amorphous plastics (PC, PSU, PPSU, PEI), and wash such parts in isopropyl alcohol and water if coolant touched them.
- **Why:** Heat build-up is the main risk in plastics and air removes it without wetting; mineral-oil fluids can cause stress cracking in amorphous plastics (MCG).
- **In CNC Studio:** In plastics leave M08 off the milling and turning tools (use M07 only if the user's machine runs air or mist on it) and put M08 on drill cycles and the parting tool; say so in a plain comment such as `(AIR BLAST - NO COOLANT)`.
- **Source:** https://www.mcam.com/mam/41701/MCG-Machinist-Toolkit-A4-EU-metric.pdf

## Peck-drill plastics and check the drill's real size before tapping
- **Rule:** Holes deeper than about 2 x D get hot: peck-drill them with frequent retracts and coolant, use slow-spiral (low-helix) drills, thin the web on bigger drills, and make holes from 25 mm upward in steps (MCG's example for Ø50: Ø12, then Ø25, then larger drills or a boring tool). Before tapping, check what size the drill really cut: most plastics close up after drilling, which makes taps tight; use spiral taps and rigid tapping cycles.
- **Why:** Heat in a deep hole melts the plastic onto the drill, and the elastic material springs back so the finished hole is smaller than the drill.
- **In CNC Studio:** Use `G83` with a peck depth (Q) for deep holes in plastic, and `G84` rigid tapping. The simulator makes a hole at the drill's diameter; say in the summary that the real hole in plastic will come out slightly undersize and should be checked (or the tap drill tried) before tapping.
- **Source:** https://www.mcam.com/mam/41701/MCG-Machinist-Toolkit-A4-EU-metric.pdf

## Size plastic parts for expansion: aim low, let them rest, then finish
- **Rule:** Plastics expand about 4-5 times as much as aluminium and 7-10 times as much as steel per degree (POM 85-110, PA about 110 micrometres per metre and degree, against 23 for aluminium and 11-12 for steel), so finish and measure only with part and room near 20 °C, aim turned diameters at the low end of the tolerance (most diameters grow after machining), and for close tolerances rough, leave the part 24 hours, then finish. Do not promise metal tolerances: MCG's best is a band of about 0.03 mm at 10 mm and 0.09 mm at 100 mm for PA and POM, 0.02-0.06 mm for unfilled PEEK; polyamides also absorb water and change size.
- **Why:** MCG: thermal expansion is up to ten times that of metals, and for better tolerances it roughs out large sections and leaves them for 24 hours before finishing; Ensinger: polyamides absorb more water than other engineering plastics and their size changes, while POM and PEEK absorb little.
- **In CNC Studio:** The simulator measures at nominal size and temperature. When the user asks for a fit like H7 in POM or PA, say what is realistic, program the size low in the zone instead of the middle, and suggest POM-C or PEEK over PA6 where a size must hold in damp conditions.
- **Source:** https://www.mcam.com/mam/41701/MCG-Machinist-Toolkit-A4-EU-metric.pdf | https://www.engineeringtoolbox.com/linear-expansion-coefficients-d_95.html | https://ensingerplastics.com/en/plastic-material-selection/dimensionally-stable | https://www.ensingerplastics.com/en-gb/thermoplastic-materials/pa-polyamide/pa-machining

## Balance the stock removal in plastics and anneal between rough and finish
- **Rule:** Remove material evenly on both sides of a plate's or bar's centreline; when one face needs pockets, take them in steps and balance them with grooves on the opposite face; support plates fully (a vacuum table is best). For tight flatness, rough, anneal, then finish with a very light cut: MCG anneals POM-C at 155 °C, PA at 160 °C, PEEK at 250 °C, heating 10-20 °C an hour, holding 10 minutes per mm of wall and cooling 5-10 °C an hour.
- **Why:** Extruded and cast stock holds stresses; cutting one side releases them and the part bows, and annealing relieves them before the last cut.
- **In CNC Studio:** Where flatness matters, rough both sides in early operations with stock left, put the anneal in a plain comment the operator sees in the export (e.g. `(ANNEAL POM-C 155 C BEFORE OP30)`), and finish in a later operation with `(STOCK FROM OP20)`; say in the summary that the simulation cannot show the bow.
- **Source:** https://www.mcam.com/mam/41701/MCG-Machinist-Toolkit-A4-EU-metric.pdf
