# Program structure and safety

## Start the program and every tool with a safety line
- **Rule:** Put a block that cancels and sets the modes at the start of the program and again at the start of each tool: on the mill `G90 G17 G21 G40 G49 G80 G94` (with the work offset, `G54`, on the tool's first positioning line), on the lathe `G18 G21 G40 G99`. Never rely on modes left over from the previous tool or program.
- **Why:** A program may start after a reset or an aborted run with cutter comp, a canned cycle, incremental mode or inch units still active; the safety block puts the control in a known state before anything moves. CIMCO's standard program has it as the first block, and Haas's start-up lines restate G90 and G54 for every tool.
- **In CNC Studio:** This matches system.md's safety block. Repeat at least `G90 G54` (and `G40 G80` when the tool before used comp or cycles) in each tool's start-up so the operator can restart at that tool's N number. The simulator always starts in default modes, so a missing safety line does not show in the report: check it by reading the program.
- **Source:** https://www.cimco.com/documentation/online/cncbook/en/Ch05_CNCLanguageAndStructure.html | https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20VF-2%20Programming%20Workbook.pdf

## Write each tool's start-up the same way, with H matching T
- **Rule:** Every mill tool starts with the same three blocks: `T1 M06 (DESCRIPTION)`, then `G90 G54 G00 X.. Y.. S.. M03` (or S and M03 on their own line), then `G43 H01 Z.. M08`, with the H number always equal to the tool number.
- **Why:** With a wrong H the control uses another tool's length, so the tool crashes into the part or cuts air. Haas recommends keeping the length offset number matched to the tool number, and its Setting 15 alarms when H and T disagree. Restating every start-up code per tool also lets any tool be run on its own.
- **In CNC Studio:** The simulator always positions the tool tip (G43 and H are accepted but not used), so a wrong H never shows in the report: check H = T (and D = T for comp) on every tool yourself. The comment on the tool-change line tells the operator what to load; write it in plain upper-case ASCII.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20VF-2%20Programming%20Workbook.pdf | https://www.cimco.com/documentation/online/cncbook/en/Ch05_CNCLanguageAndStructure.html

## Separate the Z approach from XY rapids near clamps
- **Rule:** Rapid in XY at a safe height first, then move down in Z in a block of its own, and on the way out retract Z alone before moving in XY; never combine a long XY rapid with a Z move near vise jaws, clamps or the part.
- **Why:** On many controls G00 is not a straight line: each axis runs at full rapid and the shortest move finishes first, so the tool travels at 45 degrees and then along one axis (a dog-leg). Haas's programming workbook warns to watch for obstructions for this reason, and Hurco's non-linear rapid mode moves the same way.
- **In CNC Studio:** The simulator draws G00 as a straight line, so a combined X Y Z rapid that clears the vise on screen can hit it on the machine. Keep system.md's order: `G00 X.. Y..`, then `G43 Z25. H..`, rapid down to Z2-Z5, feed into the cut; retract with `G00 Z25.` before the next XY move.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20VF-2%20Programming%20Workbook.pdf | https://support.hurco.com/wp-content/uploads/hurco_mill/NC_Programming/G_Code_Table.htm

## Send Z home with G91 G28 Z0 or G53 Z0, never G28 Z0 in absolute
- **Rule:** Retract to machine home with `G91 G28 Z0.` followed by `G90` before the next positioning, or with `G53 G49 Z0.`; never write `G28 Z0.` while G90 is active.
- **Why:** G28 first moves to an intermediate point and then goes home. With G91 and Z0 the intermediate move is zero; in G90 the intermediate point is Z0 of the work offset, so the tool rapids down to the part top (or into a part that sticks up) before going home. G53 is a non-modal move in machine coordinates and needs no switching between G90 and G91; Haas cancels length comp with G49 on that line.
- **In CNC Studio:** The simulator follows G28 through its intermediate point, so a `G90 G28 Z0.` shows up as a rapid down to the work zero, reported as a collision where it cuts material. System.md's end block (`G28 G91 Z0.` then `G90`) is right; `G53 Z0.` is supported too.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20VF-2%20Programming%20Workbook.pdf

## Put M01 after each tool and restart the spindle after an M00
- **Rule:** End each tool's section with `M01` (optional stop) before the next tool change, so the operator can stop and check the first part with Optional Stop on; use `M00` where the operator must act (re-clamp, flip the part, clear chips). After an M00, program `S.. M03` and `M08` again before the next cut.
- **Why:** M01 stops only when the operator has Optional Stop on, so it costs nothing in production. M00 always stops, and on Haas it also stops the spindle and coolant; Cycle Start then carries on with the next block, so a cut placed right after an M00 without M03 feeds into the part with the spindle stopped.
- **In CNC Studio:** M00 and M01 are recorded as stops, but the simulated spindle keeps turning after an M00, so a missing M03 after it is not flagged: check it by reading. Export already starts each later operation with M00 and a re-clamp note, followed by that operation's own tool change and M03.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20VF-2%20Programming%20Workbook.pdf

## Coolant on with the approach, off with the retract
- **Rule:** Keep this order for every tool: tool change; spindle on with the XY positioning; `G43 H.. Z.. M08` on the approach; cut; `G00 Z.. M09` on the retract; `M05` and home. The spindle runs and the coolant flows before the tool reaches the material.
- **Why:** This is the block order of Haas's and CIMCO's standard programs. On Haas an M06 also stops the spindle and coolant and lifts Z to home, but writing M09 and M05 keeps the program right on any control, and a feed into material with the spindle stopped breaks the tool.
- **In CNC Studio:** The simulator warns "Feed move with the spindle stopped" and "No spindle speed (S) programmed before cutting"; check the coolant's timing by reading. On the lathe the same order: `G96 S.. M03`, `G00 X.. Z2. M08`, cut, retract X then Z, `M09`.
- **Source:** https://web.mae.ufl.edu/designlab/TA/Manuals/Haas%20VF-2%20Programming%20Workbook.pdf | https://www.cimco.com/documentation/online/cncbook/en/Ch05_CNCLanguageAndStructure.html

## Prove a new program in single block with reduced rapid
- **Rule:** On the first run of a new or changed program: single block on, rapid override at 20-25 %, one hand on Feed Hold, then Cycle Start; once the tool is cutting as intended, single block off and let it run while you watch and listen; go back to 100 % only after the program has proved itself.
- **Why:** CIMCO names fixture (work) offset and tool length offset errors as the common first-run mistake, and those are machine settings that no check of the program itself can catch.
- **In CNC Studio:** In every summary for a new program, put this in the "check on the real machine" line and name the riskiest moves: each tool's first approach, the G28/G53 retracts, moves near the vise or chuck. The simulator checks the program, not the offsets set on the machine.
- **Source:** https://www.cimco.com/documentation/online/cncbook/en/Ch06_RunCNCProgram.html
