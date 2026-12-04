# Filip's tricks

## Keep the face mill out of the dead centre
- **Rule:** Don't run a face mill in the dead centre as that creates chatter.
- **Why:** With the cutter axis on the centreline of the surface the contact is symmetric, so the radial force flips direction every time an insert crosses the centreline and the cutter is pushed back and forth: vibration, a poor face and short insert life. Off-centre, the force keeps one direction and the inserts leave the part on one side.
- **In CNC Studio:** With a cutter 20-50 % wider than the surface, take it in one pass with the cutter axis offset from the centreline as far as the cutter still covers the far edge by 1-2 mm, at most (D - width)/2 (D63 on a 50 mm face: Y5). About D/15 already clears the craft check; if the room is less than that, a bigger cutter or two passes. Wider surfaces in passes of about 70 % of the diameter, each off-centre on its strip; roll in and out, never plunge (iteration2.md, Craft). The craft check warns "face mill runs centred" with the line when the contact arc is symmetric within 20° over a width of 50-98 % of the diameter for at least twice the diameter of path, and gives the largest offset that keeps the far edge covered by 1 mm, or asks for a bigger cutter or two passes; a face mill plunging more than 0.2 mm is an error.
- **Source:** Filip
- **By:** Filip

## Finish with radial comp so size is set with wear
- **Rule:** Use radial comp so if a part is over tolerance you can just adjust that.
- **Why:** With G41/G42 the program holds the drawing's contour and the control adds the tool radius from its offset table. When wear, deflection or a reground cutter leaves a size off, the operator changes the wear value and runs the finish pass again: no program edit, no new post, and the proven program stays as it is.
- **In CNC Studio:** Finish walls with G41/G42 D on the mill and diameters with G42 (OD) or G41 (ID) on the lathe; when a measured size is reported, name the wear to change and by how much instead of editing the program. Wear applies only with Iteration 2 on. How: mill/cutter-comp-and-wear.md (D wear) and lathe/nose-radius-and-wear.md (X and Z wear).
- **Source:** Filip
- **By:** Filip
