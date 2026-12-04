# Tolerances and fits

## Read an ISO 286 fit: H7 hole, the shaft's letter sets the fit
- **Rule:** In the hole-basis system the hole is H (lower deviation 0, so it may never be undersize) and the shaft's letter chooses the fit: H7/g6 sliding, H7/h6 locating with clearance, H7/k6 location transition (at 18-30 mm from 0.019 clearance to 0.015 interference), H7/n6 transition toward interference, H7/p6 press fit that can still be separated, H7/s6 medium drive. For 18-30 mm: H7 = 0/+0.021; g6 = -0.007/-0.020; h6 = 0/-0.013; k6 = +0.015/+0.002; n6 = +0.028/+0.015; p6 = +0.035/+0.022 mm.
- **Why:** Keeping the hole standard means the hole-making tools and processes stay the same and the fit is changed on the shaft; the letter gives the zone's position and the number its width. Example: Ø40 H7/g6 has 0.009-0.050 mm clearance (Roymech).
- **In CNC Studio:** Turn a drawing's callout into limits before programming: Ø20 H7 is 20.000-20.021, Ø20 g6 is 19.980-19.993, and judge the report's measured size against those limits, not against 20.000. Mind the simulator's precision: lathe profiles to about 0.001 mm can judge IT6-IT7, but multi-operation and rotary mill parts (about ±0.03 mm) cannot prove an IT7 bore; say so when that is the case.
- **Source:** https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/ | https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/how-to-use-iso-tolerances/ | https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/ISO_286_2s.html | https://en.wikipedia.org/wiki/IT_Grade | https://www.iim.maschinenbau.tu-darmstadt.de/CAD-Tutorial/CAD-Norminfo/3_important_standards_and_data_sheets/3_tolerances_and_fits/1_selection_and_calculation_of_fits/index.en.html

## Know what an IT grade is in microns
- **Rule:** The IT number is the width of the tolerance zone, and it grows with size: for 18-30 mm IT6 = 13 micrometres, IT7 = 21, IT8 = 33, IT9 = 52, IT10 = 84, IT11 = 130; IT7 is 12 at 3-6 mm and 35 at 80-120 mm. From IT6 upward every fifth grade is ten times wider.
- **Why:** The same callout (say H7) is tighter in absolute terms on a small part than on a big one; the width in microns is what the process, the tool wear and the measuring instrument all have to fit inside.
- **In CNC Studio:** State the zone in microns in the brief (e.g. `"Ø25 H7 = 0/+0.021"`), compare it with what the simulator can show (single-setup mill walls within half a grid cell, multi-operation parts about ±0.03 mm, lathe about 0.001 mm) and with the instrument the user will check it with ("Choose the instrument by the tolerance").
- **Source:** https://en.wikipedia.org/wiki/IT_Grade | https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/how-to-use-iso-tolerances/

## Program the middle of the tolerance zone, not the nominal
- **Rule:** When a tolerance is one-sided or unequal (H7, g6, +0.1/0), program the middle of the zone: Ø20 H7 bore 20.010; Ø20 g6 shaft 19.987 (19.980-19.993); 40 +0.1/0 as 40.05. Then hold the size by measuring and changing the wear offset, not by editing coordinates.
- **Why:** The nominal is the edge of an H zone and lies outside a g zone altogether, so a part cut to nominal sits on a limit, or is already scrap, before tool wear or deflection has moved it at all; the middle leaves room on both sides. CIMCO's sizing rule (target minus actual into the wear register) then works from a centred target.
- **In CNC Studio:** Write the mid-values into the finishing contour, cut with G41/G42 so wear can still move it, and record limits and target in the brief (`"Ø20 H7 = 20.000-20.021, programmed 20.010"`). Plastics are the exception: aim low there (materials/plastics).
- **Source:** https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/ISO_286_2s.html | https://en.wikipedia.org/wiki/IT_Grade | https://www.cimco.com/documentation/online/cncbook/en/Ch06_AdjustingCDCOffsets.html

## Measure at 20 °C, with part and instrument at the same temperature
- **Rule:** Drawing sizes hold at 20 °C (ISO 1). Let parts cool to room temperature before checking finished sizes, hold micrometers by their insulating plates (set zero with gloves or with the standard supported, not in the bare hand), and on tight tolerances correct for temperature: aluminium grows 23 micrometres per metre and degree, steel 11-12, austenitic stainless 16-17, POM 85-110.
- **Why:** A Ø100 aluminium part 10 °C warm from cutting reads 0.023 mm oversize, about an IT6 at that size. Mitutoyo shows a micrometer frame in a bare hand growing 1-2 micrometres within minutes, and caliper scales are matched to steel (10.2 micrometres per metre and degree), so warm aluminium or plastic reads wrong.
- **In CNC Studio:** Measured sizes in the report are at nominal temperature. When the user reports a size measured straight after machining, ask whether the part was cool before you name a wear change: correcting a warm aluminium part that reads big makes it undersize once it cools.
- **Source:** https://en.wikipedia.org/wiki/ISO_1 | https://www.engineeringtoolbox.com/linear-expansion-coefficients-d_95.html | https://mitutoyo.com/webfoo/wp-content/uploads/E11003-Quick-Guide.pdf

## Choose the instrument by the tolerance: calipers for tenths, micrometers for fits
- **Rule:** Use an instrument whose resolution and accuracy are about a tenth of the tolerance (the 10:1 rule). A caliper's maximum permissible error is ±0.02 mm up to 50 mm and ±0.03 mm to 100 mm (0.01-0.02 mm reading), so it suits tolerances of about ±0.1 mm and wider; IT6-IT8 fits need a micrometer (reads 0.001 mm, always used with its ratchet or friction thimble) or a bore gauge.
- **Why:** A caliper breaks Abbe's principle (its scale is beside the measured length, so jaw tilt and hand pressure add error) and has no constant-force device; a micrometer measures in line with its spindle at a set force.
- **In CNC Studio:** When you tell the user how to check a size, name the instrument: e.g. "Ø20 g6 is 13 micrometres wide: measure with a micrometer, not a caliper". Do not change a wear offset by 0.01 mm on the strength of a caliper reading.
- **Source:** https://mitutoyo.com/webfoo/wp-content/uploads/E11003-Quick-Guide.pdf | https://web.mae.ufl.edu/designlab/Advanced%20Manufacturing/Metrology/Metrology.htm

## Measure a bore with the jaws deep and read the turning point
- **Rule:** With a caliper's inside jaws, insert them as deep as they go and read the largest value (for a groove width read the smallest, for a depth the smallest). For fits, use a bore gauge zeroed on a ring gauge (or a setting micrometer), swing it through the bore and read the turning point of the indicator, the same way it was zeroed.
- **Why:** Caliper inside jaws are thin knife edges with a gap between them, an error source Mitutoyo names for small holes, and a tilted jaw reads wrong; a two-point bore gauge shows the true diameter only at the turning point of its swing, which is also how Mitutoyo sets its reference.
- **In CNC Studio:** The report gives each hole with its diameter along the depth; when a hole is near a limit, tell the user to check it at the same depths with a bore gauge, and compare with the zone from "Read an ISO 286 fit".
- **Source:** https://mitutoyo.com/webfoo/wp-content/uploads/E11003-Quick-Guide.pdf
