# Lathe workholding

## Support a part that sticks out more than three diameters
- **Rule:** Turn without support only up to about 3 × the diameter of unsupported length (a Ø25 bar: about 75 mm out of the jaws); longer parts need a tailstock or a steady rest. The chuck maker's manual asks for one on long parts, both for quality and so the part is not torn out of the jaws.
- **Why:** The cutting force bends an overhanging part: it comes out tapered instead of cylindrical, chatters and loses finish, and the lever on the jaws grows with the length.
- **In CNC Studio:** Check the stick-out of `(STOCK D.. L..)` against the finished diameter; beyond 3:1 split the work into operations (turn one end, flip, turn the other) or tell the user a tailstock is needed on the machine and add a plain comment for the operator.
- **Source:** https://www.cnccookbook.com/lathe-tailstock-basics-plus-tormach-tailstock | https://www.haascnc.com/content/dam/haascnc/en/service/reference/chuck/lmc-za---chuck-manual.pdf

## Clamp mid-stroke, low on the jaws, with the part seated
- **Rule:** Grip with the master jaws near the middle of their stroke, never at either end; grip low on the jaws rather than at the top of tall jaws, which levers them and cuts the grip; seat the part's back face against the jaw step or a locator. Use top jaws with the master jaws' serration, all three on the same serration.
- **Why:** At the ends of the stroke the chuck cannot build full grip and the part may be thrown; a part that is not seated runs out of true and can be pulled loose by the cut.
- **In CNC Studio:** `(CHUCK GRIP n)` says how many mm of the part are in the jaws (15 by default); choose a grip that fits the part and the cut, and keep tools clear of the jaws, which the simulator reports. Setup directives are removed on export, so describe the clamping in a plain comment for the operator.
- **Source:** https://www.haascnc.com/content/dam/haascnc/en/service/reference/chuck/lmc-za---chuck-manual.pdf | https://haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/lathe_workholding/lathe-boring-rings/technical-details/(05-0507%20to%2005-0509)%20HTL%20jaw%20boring%20ring%20tech%20details.pdf

## Bore soft jaws to the part for a true second operation
- **Rule:** For a second operation that must run true to the first, bore soft jaws on the machine to the diameter they will grip: all three jaws on the same serrations, a boring ring or plug clamped with the jaws away from the ends of their stroke, a corner relief so the part seats against the jaw face, and the part later clamped at about the pressure the jaws were bored at (much higher pressure deflects the jaws and reduces grip).
- **Why:** Jaws bored in place run concentric with the spindle and grip along their whole length; without the relief the part's edge holds it off the jaw face.
- **In CNC Studio:** In the second operation use `(ORIENT FLIP X)` and `(CHUCK GRIP ..)` on a diameter finished in the first, and put "bore soft jaws to Ø.." in a plain comment for the operator.
- **Source:** https://haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/lathe_workholding/lathe-boring-rings/technical-details/(05-0507%20to%2005-0509)%20HTL%20jaw%20boring%20ring%20tech%20details.pdf | https://www.haascnc.com/content/dam/haascnc/en/service/reference/chuck/lmc-za---chuck-manual.pdf

## Grip a finished diameter and measure length from a finished face
- **Rule:** Plan the first operation to face the part and finish a diameter long enough to grip; in the second, grip that diameter with the finished face against the jaw step and face the second side to the overall length measured from it. Lower the clamping pressure for thin-walled parts: a pressure set for solid stock deforms them.
- **Why:** Facing sets the reference for the next cuts, a finished diameter grips round and true, and a seated face fixes Z; a raw surface does neither.
- **In CNC Studio:** Second operation: `(STOCK FROM OP10)`, `(ORIENT FLIP X)`, `(CHUCK GRIP ..)` on the finished diameter; after a flip the zero defaults to FACE (Z0 on the new front face). Face to the overall length and check it in the measured geometry, which includes what the first operation made.
- **Source:** https://coromantstrgprod.blob.core.windows.net/files/sitecollectiondocuments%2Fdownloads%2Fglobal%2Ftechnical%20guides%2Fen-gb%2Fc-1020-18.pdf | https://www.haascnc.com/content/dam/haascnc/en/service/reference/chuck/lmc-za---chuck-manual.pdf
