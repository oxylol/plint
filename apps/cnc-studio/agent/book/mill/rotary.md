# Rotary axis

## Retract above the part's swing radius before indexing
- **Rule:** Before the rotary axis turns, lift the tool above the largest radius of the stock or fixture from the rotation axis plus a clearance, so no corner can swing into the tool; with the work zero on the axis that means Z at least the swing radius plus clearance (40 x 40 square stock: corner radius 28.3, so index from Z35 or higher).
- **Why:** A part that clears the tool at one angle can hit it at another, because the corners of square stock reach farther from the axis than its faces. CAM systems compute the index retract this way: the maximum stock radius plus an index clearance (Autodesk FeatureCAM).
- **In CNC Studio:** With `(ROTARY A)` the work zero lies on the axis, so the swing radius is the largest distance of the stock's corners from it: for `(STOCK X-40:40 Y-20:20 Z-20:20)` that is sqrt(20^2 + 20^2) = 28.3, so `G00 Z35.` before `G00 A90.`. The simulator turns the part in steps of about 1 degree and checks each against the tool, so a part swinging into it is reported like any rapid through material.
- **Source:** https://help.autodesk.com/cloudhelp/2018/ENU/FCAM/files/GUID-3E04BB51-7113-4E7E-B25E-8A590D4D6491.htm

## Put the work zero on the rotation axis
- **Rule:** For rotary work put the work offset's Y and Z (for an A axis) on the axis of rotation, not on the stock surface: find the axis once with the probe or an indicator and keep it. Every index angle then shares the same zero, and each face's Z is simply its distance from the axis.
- **Why:** The axis is the one reference that does not move when the part turns; Vectric tells users always to zero wrapped work on the centre of the cylinder because it stays constant even with an uneven or off-centre blank.
- **In CNC Studio:** `(ROTARY A)` turns about X through the work zero, so the zero must be on the axis, e.g. `(STOCK X-40:40 Y-20:20 Z-20:20)` for a 40 x 40 bar with its axis at Y0 Z0; after `A90.` the former -Y face is on top at Z20, as the top face was at A0 (`A90` brings the -Y face up, system.md). `(ROTARY B)` works the same about Y.
- **Source:** https://docs.vectric.com/docs/V9.0/VCarvePro/ENU/Help/Toolpaths/Rotary%20Machining%20and%20Wrapping/Rotary%20Machining%20and%20Wrapping.html

## Lock the rotary axis for indexed cuts
- **Rule:** For 3+1 work (index, then cut with X, Y and Z only) clamp the rotary axis after each index and release it only for moves that turn the axis while cutting. The clamp codes are machine-specific (Hurco, for example, M32/M33 to clamp and unclamp A), and some controls unclamp on their own for a commanded rotary move and clamp again after it.
- **Why:** Indexed milling puts the whole cutting torque on the rotary axis; clamped, the table holds the part rigidly instead of leaning on the drive, and the clamp code must be the user's machine's, since the same M number means something else on another control (Hurco's M10 is coolant).
- **In CNC Studio:** M10 and M11, a common brake pair, are accepted without effect; other M codes not simulated give a "has no effect in the simulation" note. Write the user's machine's clamp codes when known, otherwise a plain comment after each index, e.g. `(CLAMP A AXIS)`, so the operator sees it in the exported program.
- **Source:** https://support.hurco.com/wp-content/uploads/hurco_mill/NC_Programming/Program_Functions.htm

## Feed on a rotary move depends on the radius
- **Rule:** A rotary axis moves in degrees, so a feed in degrees per minute gives a surface feed that grows with the radius: surface feed = (deg/min) x pi x D / 360. For moves that combine a rotary and a linear axis, machines use inverse-time feed (G93: F is moves per minute, so a block takes 60/F seconds, usually computed by CAM) or a stored workpiece diameter that converts mm/min into an angular feed (Haas Setting 34).
- **Why:** A linear cut's mm/min used as degrees/min on a rotary move gives the wrong chip and cycle time, more wrong the larger the diameter (Haas).
- **In CNC Studio:** G93 is not supported (an error). A pure rotary move's F is read as degrees per minute, and a move combining A with X/Y/Z is timed from its linear length only, so its cycle time is approximate. For a surface feed vf on diameter D, a pure A move needs F = vf x 360 / (pi x D): D40 at 300 mm/min is F860. State in a comment which feed mode the real machine needs.
- **Source:** https://www.haas.co.uk/?p=1329 | https://www.haas.co.uk/resources/better-techniques/rotary-tips/add-an-extra-axis-the-easy-way/

## Rotary positions add up past 360 degrees
- **Rule:** An absolute A position counts whole turns: A720. is two turns from A0., and going back to A0. from there turns two turns the other way unless the control is set to take the shortest route. Keep absolute index angles within one turn, use G91 for repeated equal steps, and know which way the table will turn on its way home.
- **Why:** On a Haas the 4th axis runs over plus or minus 99999.999 degrees, and without the shortest-route setting a return to zero unwinds every turn programmed, which costs time and surprises the operator (Haas).
- **In CNC Studio:** A values are taken as written: absolute A accumulates past 360 and G91 adds to the current angle, so the part turns the long way when told to. Retract above the swing radius (entry above) before any long turn; the simulator checks the whole swing against the tool.
- **Source:** https://www.haas.co.uk/resources/better-techniques/rotary-tips/taking-the-most-direct-route/

## Convert a surface distance to degrees with 360 / (pi x D)
- **Rule:** A wrapped feature is a flat drawing rolled around the cylinder, whose flat width is the circumference pi x D; a distance s along the surface is therefore s x 360 / (pi x D) degrees of rotation, at the diameter on which the drawing gives the size. D40: 1 mm of surface is 2.865 degrees.
- **Why:** The rotary moves in degrees while the drawing gives millimetres; wrapping software and the control's cylindrical mapping both work from the diameter or radius you give them, so a wrong diameter stretches or shrinks the feature (Vectric, Haas G107).
- **In CNC Studio:** Move A alone or together with X (a helix, a wrapped slot) with Z at the radius being cut: a 20 mm long slot 2 mm deep around a D40 bar, sized at the surface, is `G01 Z18.` then `G01 A57.296` (20 x 360 / (pi x 40)), with F from the entry above. Check its length and depth with `inspect_part` (a section through the bar) rather than pictures.
- **Source:** https://docs.vectric.com/docs/V9.0/VCarvePro/ENU/Help/Toolpaths/Rotary%20Machining%20and%20Wrapping/Rotary%20Machining%20and%20Wrapping.html | https://www.haas.co.uk/resources/better-techniques/rotary-tips/cylindrical-mapping/
