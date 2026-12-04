# Cutter compensation and wear

## Program the part edge and let D carry radius and wear
- **Rule:** With G41/G42, program the finished contour itself (the drawing's edge, not the tool centre). The control offsets it by the tool radius plus that offset's wear. Use G41 for climb with M03: outside contours clockwise, pockets counter-clockwise. Never combine this with a CAM path posted in "wear" mode, which is already the tool centre and expects only the small difference in the register; together they cut a full radius off size.
- **Why:** There are two conventions. In "control" comp the register holds the radius and the program is the part; in "wear" comp the CAM computed the centre line and the register holds only a correction near zero. Mixing them is a classic scrapped part.
- **In CNC Studio:** `G41 D1` uses T1's radius from the tool table plus its D wear (Iteration 2 on). A contour that measures one tool radius off (5 mm with a D10) means the conventions are mixed.
- **Source:** https://help.autodesk.com/cloudhelp/ENU/Fusion-CAM/files/GUID89C78618-20FD-4A82-BFB4-BC66AFE417DD.htm | https://linuxcnc.org/docs/html/gcode/tool-compensation.html

## Correct a size with D wear, not with the program
- **Rule:** When a compensated wall measures off size, keep the program and change the wear. The change is half the error on a width or diameter, because each side moves, and negative to remove more. Outside width 40.04 instead of 40.00: D wear -0.02. Pocket 39.96 instead of 40.00: also -0.02. Then run the finish pass again and measure.
- **Why:** The program keeps its mid-tolerance sizes for every tool that will run it (measure/tolerances-and-fits). The register is where tool wear and deflection are absorbed, and it goes back to zero for a sharp tool.
- **In CNC Studio:** Enter it in the Tools tab's D wear column, or in the program as `G10 L13 P1 R-0.02` (with G91 active it adds to the current value). It counts after G40 and a new G41/G42, or a side switch; a change while comp is on gives an info message. The context lists `wear D-0.02` on the tool. When the user reports a measured size, answer with the wear change.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://help.autodesk.com/cloudhelp/ENU/Fusion-CAM/files/GUID89C78618-20FD-4A82-BFB4-BC66AFE417DD.htm

## Switch comp on and off on straight lines clear of the part
- **Rule:** Put G41/G42 on a straight line that starts away from the part and is at least as long as the largest radius (plus wear) the tool could have, then blend onto the wall with a tangent arc. Leave the same way and cancel with G40 on a straight line, also at least one radius long. Never switch comp on or off on an arc, and keep the tool moving while it touches the finished wall: no dwell, no stop, no move straight into the wall.
- **Why:** During the start-up line the tool moves at an angle from the uncompensated to the compensated position; on the part, that nicks the wall. Controls refuse comp that starts on an arc. The arc builds and releases the load gradually; a tool that stops on the wall or meets it square leaves a dwell mark or a notch.
- **In CNC Studio:** E.g. a D10: a G41 line to the start of an R8 arc, the arc onto the wall, the contour, an R8 arc off, a G40 line away; the arc must be larger than the tool radius plus wear, or the simulator reports a gouge. This extends system.md's lead-in rule (at least the tool radius) with the line-then-arc order. The simulator reports "Cutter compensation cannot start on an arc" as an error and "still active at end of program (missing G40)" as a warning.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://tormach.com/cutter-compensation-g40-g41-g42 | https://linuxcnc.org/docs/html/gcode/tool-compensation.html | https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf

## Make every concave arc larger than tool radius plus wear
- **Rule:** Inside arcs on a compensated path (lead-in arcs, pocket corners, fillets) need a radius larger than the tool radius plus the largest positive wear the operator may add. CAM gives this margin a name, the compensation radius allowance; keep it no bigger than needed, since it rounds corners.
- **Why:** The control has to fit a circle of the compensated radius tangent to every point. On a tighter concave arc the offset reverses and gouges, or the control alarms. A corner exactly the tool radius also buries the tool and chatters.
- **In CNC Studio:** Errors "Tool radius … is too large for arc radius … (gouge)" and "Cutter compensation reversed this arc", and the warning "inside corner could not be resolved". A positive D wear makes the radius larger, so a corner that passes at zero wear can fail after `G10 L13 P1 R0.05`. A drawn corner smaller than the tool radius needs a smaller tool (system.md).
- **Source:** https://help.autodesk.com/cloudhelp/ENU/Fusion-CAM/files/GUID63E7157F-5214-4357-9C27-5366F0B8D900.htm | https://emc.sourceforge.net/Handbook/node90.html

## Comp on the finishing pass, roughing on the tool centre
- **Rule:** Rough on a tool-centre path that leaves an even allowance, and put G41/G42 on the finishing pass of the walls that carry a tolerance. Only use comp where the size matters: a new tool with moderate cutting data usually holds about 0.1 mm without it.
- **Why:** The wear register is there to trim the final size. On roughing it does nothing useful, and a roughing path with comp can fail on corners and arcs that the finishing path handles.
- **In CNC Studio:** E.g. rough the contour on the tool centre 0.3 mm outside the finished size, then one `G41 D2` finishing pass on the drawing contour, and name the comp lines in the brief. Iteration2: finish contours with comp so the operator can correct size with wear.
- **Source:** https://help.autodesk.com/cloudhelp/ENU/Fusion-CAM/files/GUID89C78618-20FD-4A82-BFB4-BC66AFE417DD.htm | https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf

## Fix wall taper before you touch wear
- **Rule:** Measure a tolerance wall at the top and at the bottom. If the two differ, the wall is tapered by tool deflection, and wear cannot fix that because it moves the whole wall in parallel. First make the finishing pass lighter or repeat it (spring pass), then set the wear on what is left.
- **Why:** Wear compensates for tool wear and deflection only as a parallel shift. A taper "corrected" with wear brings one end into tolerance and leaves the other out.
- **In CNC Studio:** A taper never appears in the report. When the user reports two sizes on one wall, explain that it is deflection and change the finishing pass (smaller ae, spring pass), not the wear.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://cdn.shopify.com/s/files/1/0612/0733/files/Milling-_Corner_Engagement.pdf

## Set a replaced tool's wear back to zero
- **Rule:** A wear value belongs to the tool that is in the holder now. When that tool is replaced or reground, set its wear to 0 and correct again from the first part's measurement. A tool that cuts to size runs at 0.
- **Why:** A worn tool's -0.03 applied to a sharp new tool cuts the next part 0.06 mm small on an outside width.
- **In CNC Studio:** Wear is kept per offset number in the Tools tab and is machine state: it stays from job to job. Read the `wear D…` lines in the context before you simulate a new job, and say when a non-zero wear is set.
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf
