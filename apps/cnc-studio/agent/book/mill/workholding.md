# Workholding

## Centre the part in the vise and grip it below the jaw tops
- **Rule:** Clamp the part in the middle of the jaw length, resting on the vise ways or on parallels; if it must sit at one end, put a dummy piece of the same size at the other end. Choose parallels so the bottom of the part is at or below the top of the jaws, and always fit jaw plates.
- **Why:** Clamping at one end, or on a part standing above the jaws, makes the movable jaw lift and costs seating and accuracy (Kurt's vise instructions); parallels exist to set how much of the part the jaws grip (CIMCO).
- **In CNC Studio:** `(VISE GRIP n)` is how many mm of the part's sides the jaws hold, measured up from its bottom; the simulated jaws exist only with a VISE line, are centred on the part along X and are max(WIDTH, part length + 20) mm long (WIDTH 150 by default). Choose GRIP from the depths: everything you cut must stay above the jaw top (system.md), so a deep side feature means a smaller grip, a taller parallel or another setup. Note an off-centre clamping or a dummy piece in a plain comment for the operator.
- **Source:** https://www.manualslib.com/manual/2558664/Kurt-Hdl6.html?page=6 | https://www.cimco.com/documentation/online/cncbook/en/Ch10_ViseAndAccessories.html

## Direct the cutting force into the fixed jaw and the locators
- **Rule:** Lay out the cuts so the main cutting force pushes the part toward the solid locating elements (the fixed jaw, the vise floor or parallels, a stop), not toward the movable jaw or a clamp; the clamps and the movable jaw only hold the part against the locators, and their force too goes into a support, never into an unsupported area.
- **Why:** Locators are designed to take the main cutting forces, clamps are not (Carr Lane); a movable jaw pushed by the cut can open or lift.
- **In CNC Studio:** The simulated vise has plain jaws on both Y sides with no fixed or movable one; say in a plain comment which side is the fixed jaw (e.g. `(FIXED JAW AT -Y)`), and plan heavy side cuts so they push toward it.
- **Source:** https://www.carrlane.com/engineering-resources/fixture-design-principles/locating-clamping-principles

## Clamp only as hard as the cut needs
- **Rule:** Tighten the vise with its own handle, no extension, hammer or impact wrench, and match the pressure to the part and the expected cutting forces; if more force is needed, the vise is too small. Hold thin-walled and fragile parts with a light, even grip.
- **Why:** A vise can exert tremendous force: over-tightening deforms fragile parts (CIMCO), a thin-walled part springs back after unclamping and comes out of size (Sandvik's reaming troubleshooting lists it under undersize holes; keep the clamping uniform on thin walls), and extensions and hammer blows damage the screw and thrust bearing (Kurt).
- **In CNC Studio:** When the measured geometry shows thin walls or a thin plate in the jaws, add a plain comment for the operator about light, even clamping, and keep the finishing passes after the roughing so the operator can ease the vise at an `M00` between them if the part needs it.
- **Source:** https://www.manualslib.com/manual/2558664/Kurt-Hdl6.html?page=6 | https://www.cimco.com/documentation/online/cncbook/en/Ch10_ViseAndAccessories.html | https://www.sandvik.coromant.com/en-gb/knowledge/reaming/how-to-ream-a-hole

## Cut soft jaws at working pressure, on a spacer
- **Rule:** To hold a part on finished or odd-shaped faces (a second operation), machine aluminium soft jaws to its shape: clamp a spacer bar between the jaws, cut the pocket, remove the spacer, and close the vise with the same pressure for every part (torque wrench or a mark on the vise).
- **Why:** Jaws cut at one spacing and pressure hold the part true only when closed the same way again; the same pressure each time keeps the location repeatable (CIMCO).
- **In CNC Studio:** The simulated jaws are flat boxes holding GRIP mm; keep `(VISE GRIP n)` for the height the soft jaws hold and write the instruction in a plain comment, e.g. `(USE SOFT JAWS - CLAMP ON FINISHED FACES)`, which Export keeps for the operator.
- **Source:** https://www.cimco.com/documentation/online/cncbook/en/Ch10_ViseAndAccessories.html

## On a weak setup, feed toward the strong direction
- **Rule:** Mount fixtures low and close to the table, align the feed with the direction in which the machine and fixture are strongest, avoid cutting where the part is poorly supported, and with a weak fixture feed toward the table; where the part or fixture is weak in one direction, up (conventional) milling can vibrate less.
- **Why:** Much vibration comes from the fixture and the workpiece, not the tool; force into a supported direction stiffens the setup and force against a weak one excites it (Sandvik's vibration guide; its troubleshooting also lists improving the fixturing).
- **In CNC Studio:** A part held by a small GRIP and standing tall above the jaws is such a weak setup: keep it as low as the depths allow and put the heaviest cuts near where it is held. Climb milling is the default (system.md); if you choose conventional milling for this reason, say why.
- **Source:** https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration | https://www.sandvik.coromant.com/en-gb/knowledge/milling/troubleshooting-milling
