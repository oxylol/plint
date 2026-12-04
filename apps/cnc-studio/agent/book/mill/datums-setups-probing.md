# Datums, setups and probing

## Locate from machined faces, as the drawing dimensions the part
- **Rule:** Choose the datum faces from the way the drawing is dimensioned, machine them first and locate every later setup on them, not on raw stock: three points on the primary face, two on the secondary, one on the end (3-2-1), spaced as far apart as possible, and never two locators controlling the same direction. The holding must be more accurate than the part; fixtures are typically made to 20-50 % of the part's tolerance.
- **Why:** A part located on rough or unrelated faces carries their error into every feature, and redundant locating makes it rock or bend; locators on machined surfaces, chosen from the print's dimensioning, give the most accurate location (Carr Lane).
- **In CNC Studio:** Put the work zero where the drawing's dimensions start: `(ZERO TOP CORNER)` or `(ZERO PART X.. Y.. Z..)` when they run from a corner or a feature, the default top centre for a symmetric part. Machine the faces later setups clamp and probe on in the first operation, as system.md ("keep a flat datum to clamp on") and iteration2.md's Probing section ask.
- **Source:** https://www.carrlane.com/engineering-resources/fixture-design-principles/locating-clamping-principles

## Calibrate the probe before it measures anything
- **Rule:** A touch probe gives true sizes only after calibration: its length on a known reference surface (Inspection Plus O9801), the stylus offset from the spindle centre in a bored hole (O9802) and the ball radius in a ring gauge of known size (O9803). Recalibrate on first use, after fitting a new stylus, after a crash or a suspected bent stylus, at regular intervals, and every time it is loaded if the shank does not relocate repeatably.
- **Why:** The stored radius and length are the electronic trigger points, not the physical sizes, and the stylus never runs exactly on centre; without calibration the run-out and trigger distance go into every measurement (Renishaw).
- **In CNC Studio:** The simulated probe is ideal (ball exactly its D, on centre), so calibration cycles are not built in and `G65 P9801` to `P9803` fail with "macro program not found": keep them out of part programs and note in a comment that the probe must be calibrated on the machine. Switch it on and off with `G65 P9832` and `G65 P9833`, which are empty built-in cycles here and real ones on the machine.
- **Source:** https://www.haascnc.com/content/dam/haascnc/en/service/reference/probe/renishaw-inspection-plus-programming-manual---2008.pdf | https://www.renishaw.com/en/questions-on-renishaw-inspection-touch-probes--15719

## Move the probe near the part only with protected positioning
- **Rule:** With the probe in the spindle and switched on, go from a safe plane to each start position with the protected-positioning cycle (`G65 P9810`) at no more than the safe fast feed found at installation, never with G00 or G01. Start each measuring cycle from its nominal position: the cycles search up to 4 mm past the expected surface in Z and 10 mm in X/Y by default, and around a boss or web they first step out 5 mm (R) before going down.
- **Why:** P9810 stops the machine with a PATH OBSTRUCTED alarm if the stylus touches anything on the way, so a wrong offset or a forgotten clamp costs an alarm instead of a stylus (Renishaw).
- **In CNC Studio:** As iteration2.md says, a probe touching on G00/G01 is an error and P9810 touching anything raises #3000; its default feed here is F1000. The built-in cycles search 4 mm (Q) past the nominal surface in X and Y as well as Z, and around a boss or web they step out by Q plus the ball radius, not R. A typical start: `T20 M06`, `G43 H20 Z100.`, `G65 P9832`, `G65 P9810 Z10.`, then the measuring cycle.
- **Source:** https://www.haascnc.com/content/dam/haascnc/en/service/reference/probe/renishaw-inspection-plus-programming-manual---2008.pdf

## Take X and Y from two opposite touches, not from one side
- **Rule:** Set X and Y from a feature probed on both sides (a bore or boss, a pocket or web) rather than from single surfaces: the centre is the midpoint of two touches and does not depend on the calibrated ball radius, while a single-surface position does. Use a single surface for Z (the top face) and where no two-sided feature exists.
- **Why:** Renishaw's stored ball-radius values give the true size of a feature and the true position of single surfaces: an error in them shifts a one-sided zero but cancels out of a centre.
- **In CNC Studio:** `G65 P9814 D.. S1` (bore; with Z a boss) or `G65 P9812 X.. S1` / `Y.. S1` (pocket; with Z a web) set G54 to the centre, and `G65 P9811 Z0. S1` sets Z. The report's "Setting the work zero" block says which references the probe can reach; with the sides inside the jaws, a bore or boss is often the only two-sided choice. Test the routine with `(FIXTURE ERROR ...)` as iteration2.md describes.
- **Source:** https://www.haascnc.com/content/dam/haascnc/en/service/reference/probe/renishaw-inspection-plus-programming-manual---2008.pdf

## Probe a size at mid-tolerance, with H as the tolerance and not T
- **Rule:** In Renishaw Inspection Plus the tolerance word is H, and T is the number of the tool offset the cycle updates. Give the middle of the tolerance as the nominal and half the band as H: 50.0 +0.4/0 is probed as 50.2 H0.2 (Renishaw's own example; why the middle: measure/tolerances-and-fits).
- **Why:** On a real control a T meant as a tolerance makes the cycle write a measured error into a tool offset.
- **In CNC Studio:** The built-in cycles read T as the tolerance (iteration2.md, "T a tolerance"; out of tolerance raises #3000 = 95) and ignore H. Exported programs keep the G65 calls as written and the machine's Renishaw cycles run them: in a program meant for the machine, give the tolerance as H and leave T out, or tell the user plainly that each T must become H before it runs.
- **Source:** https://www.haascnc.com/content/dam/haascnc/en/service/reference/probe/renishaw-inspection-plus-programming-manual---2008.pdf

## Give every setup its own work offset, and load repeat parts against a stop
- **Rule:** Give each setup its own work offset (G54 for OP10, G55 for OP20 ...) instead of re-touching one offset; write known offsets from the program with G10 L2; and in a batch, load each part against a vise stop (X) and the fixed jaw (Y) so the offset stays valid from part to part.
- **Why:** Separate offsets let the operator re-run any operation without re-setting the others (Haas controls have G54-G59 plus up to 99 more for this), and a vise stop lets parts be loaded precisely (CIMCO).
- **In CNC Studio:** G54-G59, G10 L2 and G52 are supported (not G154 or G110 and up), and the probing cycles' S1-S6 update G54-G59. Write an offset with `G10 L2 P2 X.. Y.. Z..` (P1 = G54, P2 = G55 ...), not G10 L20: the simulator writes G10 L20 to G54 whatever P says. In the simulation every G5x starts at the operation's own work zero (the ZERO directive) until a G10 or a probing cycle changes it, so a different G5x per operation costs nothing here and keeps the exported program's offsets apart; name it in a comment, e.g. `(WORK OFFSET G56 = OP30, ZERO TONGUE FACE)`.
- **Source:** https://www.haas.co.uk/resources/better-techniques/control-tips/developing-offsets/ | https://www.cimco.com/documentation/online/cncbook/en/Ch10_ViseAndAccessories.html
