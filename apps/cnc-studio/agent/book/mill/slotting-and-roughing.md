# Slotting and roughing

## Cut a slot with a tool smaller than the slot
- **Rule:** Mill a slot with a tool smaller than its width whenever you can: rough the middle, then finish each wall with a light side cut. Sandvik makes keyways the same way, in two steps: rough the full length with an undersized end mill, then finish the sides with a small radial cut.
- **Why:** A tool as wide as the slot climbs on one wall and cuts conventionally on the other, so it is pushed to one side and the width is never true. A smaller tool can be put to size with comp and wear.
- **In CNC Studio:** E.g. a 12 mm slot: a D8 down the middle in depth steps, then a `G41 D…` finishing loop around the slot outline (counter-clockwise, climb). The measured geometry gives the slot width; correct it with D wear (cutter-comp-and-wear).
- **Source:** https://haastech.tamu.edu/wp-content/uploads/sites/5/2016/05/Autodesk_CNCBOOK.pdf | https://www.sandvik.coromant.com/en-us/knowledge/milling/groove-or-slot-milling

## Trochoidal slots: tool under 70 % of the slot, steps of 10-15 % of D
- **Rule:** For deep slots, hard materials or a weak setup, cut the slot trochoidally. The tool is at most 55-65 % (Helical) to 70 % (Sandvik) of the slot width, each loop steps 10-15 % of D forward, the axial depth goes up to 2 × D within the flute length, and the feed rises for the thin chip.
- **Why:** A small step keeps the engagement arc and the radial force low and even, so the whole flute length can work and the chips get out. A full-width slot has half the tool's circumference in the cut.
- **In CNC Studio:** Program the D-shaped loops (a G03 semicircle forward, back along the chord, step on), written out or as a Macro B WHILE loop that advances each turn. The engagement report shows the arc, ae per loop and the feed spent in air. The TOOL line's L must cover the depth, or the simulator warns about shank rub. Feed: see feeds-speeds-chip-thinning; the rub check flags a feed too low for the chip.
- **Source:** https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf | https://www.sandvik.coromant.com/en-us/knowledge/milling/groove-or-slot-milling | https://www.iscar.com/Catalogs/Publication/english_1/Milling_Applications_and_Cutter_Basics_Guide/Milling_Applications_and_Cutter_Basics_Guide.pdf

## Rough narrow and deep rather than wide and shallow
- **Rule:** Where the path allows (open sides, adaptive-style loops), rough with a width of cut of about 7-30 % of D and an axial depth up to 2 × D the flutes can reach, not a 50 % stepover at a shallow depth. In steel and stainless start at about 1 × D, and with a stick-out over 4 × D keep ap at or below 1 × D (mill/chatter-and-deflection). Raise the feed for chip thinning.
- **Why:** The load spreads along the whole flute and the radial force and heat per edge drop, so wear is even. Helical's tests show about twice the removal rate with longer tool life (a ½" end mill in 17-4 PH stainless at 12 % ae and 1 × D depth).
- **In CNC Studio:** This puts numbers on iteration2's "smaller width of cut with a larger depth". system.md's "up to 1 × D in aluminium for side milling" holds for a wide cut; at ae of 30 % of D or less, up to 2 × D. The engagement report gives ae %, ap and removal rate per tool, so compare the two plans by removal rate and cycle time.
- **Source:** https://mae.ufl.edu/designlab/Advanced%20Manufacturing/Helical_Machining_Guidebook.pdf | https://www.iscar.com/Catalogs/Publication/english_1/Milling_Applications_and_Cutter_Basics_Guide/Milling_Applications_and_Cutter_Basics_Guide.pdf | https://www.sandvik.coromant.com/en-us/knowledge/milling/vibration

## Full-width slots: few flutes and clear the chips
- **Rule:** When a slot has to be cut at the tool's full width, use a cutter with room for chips: 2-3 flutes in aluminium, 4 in steel. Clear the chips with air or coolant, and keep the depth per pass at system.md's default (0.5 × D in aluminium, about half that in steel).
- **Why:** In a full slot the chips can only leave up the flutes. With too many flutes they pack, get cut again and break the tool.
- **In CNC Studio:** Put the flute count in the TOOL line, e.g. `(TOOL T3 FLAT D8 L20 Z3 "END MILL D8 Z3")`, since the rub check uses it. The engagement report shows a 180° contact arc and ae at 100 % of Ø.
- **Source:** https://www.harveyperformance.com/in-the-loupe/successful-slotting-with-miniature-cutting-tools/ | https://www.sandvik.coromant.com/en-us/knowledge/milling/groove-or-slot-milling

## Plunge-rough deep cavities with long tools
- **Rule:** For deep cavities and slots that need a long overhang, rough by plunging: feed straight down along the tool axis, lift, step sideways, repeat, then finish the walls with a side-milling pass, because the plunges leave cusps. A smaller step leaves smaller cusps.
- **Why:** The cutting force goes along the axis, the stiffest direction of the machine, so a long tool stays stable where side milling would chatter. The chips are small and easy to clear.
- **In CNC Studio:** Use a centre-cutting end mill and G01 Z plunges, or a G81 pattern with the end mill. The measured geometry shows the cusps left on the walls for the finishing pass.
- **Source:** https://www.iscar.com/Catalogs/Publication/english_1/Milling_Applications_and_Cutter_Basics_Guide/Milling_Applications_and_Cutter_Basics_Guide.pdf | https://www.sandvik.coromant.com/en-us/knowledge/milling/groove-or-slot-milling
