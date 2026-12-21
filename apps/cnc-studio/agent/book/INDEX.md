# CNC Studio shop book

Checked shop facts and tricks for programming the mill and the lathe in CNC Studio, one rule per entry, each with why, how it applies in CNC Studio and its source. Read this index at the start of a job, then the topic files that fit it (machine, operations, material, tolerances) before you write or change a program, and name the entries you applied in the closing `Book:` line. Filip's own tricks are in filip/tricks.md and take precedence over every other entry. For a job in wood, plywood or MDF, read the wood/ files that fit it first: cutting data, coolant, holding and the direction of cut are different there, and where a wood entry disagrees with another entry (Filip's tricks excepted) or with a default of the instructions, the wood entry holds for wood.

What the simulator does not show, so the entries do not repeat it: it cuts geometry only. Cutting forces, tool, part and wall deflection (walls measure straight and true), chatter, heat, chips, coolant (M08 is recorded, nothing more), surface roughness, burrs, built-up edge, coatings, tool wear (with Iteration 2 only the D, X and Z wear offsets; not H length wear or nose-radius wear), clamping force and distortion, soft jaws, tailstock and steady rest, centre height, and melting or warping of plastics are not modelled. Nor, as system.md says, the lathe's C axis and live tooling, G68 rotation, G51 scaling and mirroring, or other dialects. In wood it also knows no grain, knots, tear-out, burning or moisture movement, has nothing under or around the stock except the vise (no spoilboard, clamps or screws), and keeps a part in place after it has been cut free. A rule about any of these is yours to apply: the report will not flag it, so state the risk in the summary when it matters.

- filip/tricks.md — Filip's own tricks in his words: the face mill off the dead centre, radial comp so size is corrected with wear.
- mill/face-milling.md — Cutter width against the surface, off-centre position, pass overlap, entry and exit, and the finish of a face.
- mill/cutter-comp-and-wear.md — G41/G42 with D, lead-in and lead-out, inside corners, and correcting size with D wear instead of editing the program.
- mill/pockets-and-entry.md — Pocket roughing, ramping and helical entry, pre-drilled starts, corner radii against the tool, and floor finishing.
- mill/contours-and-finishing.md — Outside and inside contours, climb milling, finish allowance, spring passes, and wall and floor finish.
- mill/slotting-and-roughing.md — Full-width slots, adaptive and trochoidal roughing, width against depth of cut, and stock left for finishing.
- mill/drilling.md — Spot drilling, drill choice, G81/G83 cycles, peck depth, chip evacuation, and through and blind holes.
- mill/tapping-and-thread-milling.md — Tap drill sizes, rigid tapping with G84, thread depth, and when to thread mill instead.
- mill/reaming-and-boring.md — Stock left for a reamer, reaming speeds and feeds, boring bars, and holding tight hole tolerances.
- mill/chamfers-and-deburring.md — Chamfer mills and spot drills for edges, chamfer depth and position, and deburring passes.
- mill/chatter-and-deflection.md — Causes of chatter, stick-out and tool deflection, and how to change speed, engagement or setup to stop it.
- mill/feeds-speeds-chip-thinning.md — Cutting speed and feed per tooth, chip thinning at small width of cut, and the minimum chip before rubbing.
- mill/workholding.md — Vise setup, jaw height and grip, parallels, soft jaws, clamping force, and what the holding allows the tool to reach.
- mill/datums-setups-probing.md — Choosing datums, work offsets, re-clamping between operations, and touch probing to set and check the zero.
- mill/rotary.md — 4th-axis indexing, putting the work zero on the axis, clamping before cutting, and wrapped toolpaths.
- lathe/turning.md — OD roughing and finishing, G71/G70 profiles, depth of cut, feed, constant surface speed and the speed limit.
- lathe/nose-radius-and-wear.md — Nose radius against finish and feed, nose radius compensation, and correcting size with X and Z wear.
- lathe/grooving-and-parting.md — Groove and parting tools, G75, feeds and pecking, centre height, and parting off near the chuck.
- lathe/threading.md — G76 and G92 threading, infeed method, number of passes, thread depth, and run-out.
- lathe/boring-and-drilling.md — Centre and twist drilling on the axis, G74 pecking, boring bar size and overhang, and ID finishing.
- lathe/workholding.md — Chuck jaws and grip length, stick-out against diameter, soft jaws, and tailstock support.
- materials/aluminium.md — Aluminium alloys (EN AW-6082, 7075 and others): cutting data, built-up edge, tool geometry and coolant.
- materials/steels.md — Structural and alloy steels (S355, C45, 42CrMo4 and others): cutting data, tool grades and chip control.
- materials/stainless.md — Stainless steels (1.4301/304, 1.4404/316L and others): work hardening, cutting data and tool choice.
- materials/plastics.md — Plastics (POM, PA, PE, PEEK and others): sharp tools, heat, clamping and holding size.
- wood/species.md — Furu, gran, björk, ek, ask and bok: density, hardness, what each is like to cut, and end grain.
- wood/grain-and-tear-out.md — Grain direction, tear-out, climb or conventional in wood, end grain first, the finishing pass, and dull edges in softwood.
- wood/thin-parts.md — Skinny parts: slender features along the grain, straight grain, thin walls level by level, the order of cuts, and the skin that holds small parts.
- wood/knots-and-resin.md — Sound and dead knots, their density, keeping them out of thin sections, torn grain around them, epoxy for loose ones, and resin on the cutter.
- wood/moisture-and-movement.md — How much wood moves with moisture, wood dried and rested for the job, cupping after uneven cuts, and boards that stay flat.
- wood/cutters.md — Upcut, downcut and compression spirals, flute count, carbide or steel, carving cutters, and wide surfacing cutters.
- wood/cutting-data.md — Chip load by cutter size for softwood, hardwood, plywood and MDF, slow spindles, tuning, depth per pass, ramps, burning, cutting dry, and dust.
- wood/plywood-and-mdf.md — Clean faces in plywood and faced board, real sheet thickness, sheet for stable parts, MDF's wear and swelling, and screws in MDF.
- wood/holding-and-cutting-free.md — Wood in the vise, screws and clamps on a spoilboard, tape and vacuum, tabs, how deep a through cut goes, and flattening a warped board.
- wood/holes-and-joints.md — Brad-point drills and drilling speeds, bored holes, dogbone corners, joint clearance set with wear, wall thickness beside mortises and dowels, and pilot holes.
- program/structure-and-safety.md — Program order, the safety block, tool changes, clearance and retract heights, and safe starts and ends.
- measure/tolerances-and-fits.md — ISO tolerances and fits, reading tolerances off a drawing, measuring, and how to hold a size in production.
