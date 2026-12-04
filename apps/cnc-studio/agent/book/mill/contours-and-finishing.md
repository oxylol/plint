# Contours and finishing

## Finish walls with a radial cut of 2-5 % of the diameter
- **Rule:** Rough the walls to an even allowance, then finish with a radial depth of 2-5 % of the tool diameter (0.2-0.5 mm on a D10), climb milling. Raise the feed to make up for the thin chip (see feeds-speeds-chip-thinning).
- **Why:** A light, even finishing cut bends the tool the same amount all the way round, so the size repeats and a wear correction means something.
- **In CNC Studio:** Rough on the tool centre 0.3 mm outside the finished size, then finish with `G41 D…` on the drawing contour. The engagement report shows the finishing ae in mm and %. The rub check warns when the chip gets too thin at that ae and suggests a feed.
- **Source:** https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Take the last wall pass at full depth
- **Rule:** When the walls were roughed in depth steps, finish in one pass over the full wall height if the flute length allows. Take a through wall a little below the part's bottom, without touching the vise or the table.
- **Why:** Stepped roughing leaves a line at each step; one full-depth pass removes them. Going slightly below the bottom leaves no flash when the part is turned over.
- **In CNC Studio:** Pick a finishing tool whose L covers the wall (beyond L the simulator warns about shank rub). With `(VISE GRIP 8)`, keep the extra depth above the jaws; jaw contact is reported.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Repeat the finishing pass on tall walls
- **Rule:** On tall or thin tolerance walls, run the finishing path a second time at the same position (a spring pass). When the finishing tool is in contact deeper than about 3 × D, or touches wall and floor at once, cut the feed by up to 50 %.
- **Why:** Cutting pressure bends the tool and leaves the wall tapered, oversize at the bottom. The second pass, at almost no load, removes what the bend left.
- **In CNC Studio:** Here the second pass removes nothing: the engagement report shows about zero ae on it and the cycle time grows. Program it anyway on tall tolerance walls and say why in the brief.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf

## Roll around outside corners
- **Rule:** On a profile, take outside corners as an arc around the corner point (the tool pivots on the corner), not by running to the corner, stopping and turning.
- **Why:** A sharp change of direction at an outside corner gives a thick exit chip and a moment of standstill that marks the corner.
- **In CNC Studio:** With G41/G42 the simulator rolls around outside corners by itself. On a tool-centre path, add a G02/G03 of the tool radius around each outside corner.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/cutter-path-and-chip-formation

## Climb mill unless the surface has a hard skin
- **Rule:** Climb (down) mill walls and contours by default. Mill conventionally (up) through cast or forged skin, flame-cut or case-hardened surfaces, or on a machine with play in its screws.
- **Why:** Climb milling starts the chip thick and ends it thin: less rubbing and heat, a better finish, longer tool life, and a force that pushes the part down. Conventional milling starts the cut under a hard skin instead of hitting it from outside.
- **In CNC Studio:** Climb is system.md's default: G41, outside contours clockwise, pockets counter-clockwise, with M03. When the stock is a casting or flame-cut and the first pass is conventional (G42), say so in the brief.
- **Source:** https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf | https://www.iscar.com/Catalogs/Publication/english_1/Milling_Applications_and_Cutter_Basics_Guide/Milling_Applications_and_Cutter_Basics_Guide.pdf
