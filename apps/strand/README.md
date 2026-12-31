# Strand

3D prints that no slicer makes: walls whose line swings and loops, layers that rise and dip, strands that stand in the
air. A generator with controls, a simulator that shows and checks the print strand by strand, and Claude writing raw
G-code. For Filip's Bambu Lab P2S. `https://strand.${DOMAIN}`, port 5300, stack `strand`, no login.

Filip asked for it on 2026-12-31: like CNC Studio, for unconventional 3D printing, in the look of Plint, with both a
G-code generator and Claude writing the code. His choices: all four families (shaped walls, curved layers, in the air,
his own STL printed oddly); Claude writes plain lines for small things and loops for big ones; the finished print is a
file he downloads; made for the computer, with a simpler page on the phone.

**Nothing has been printed yet.** The simulator knows geometry, not plastic: it proves that nothing collides and that
strands are held, not how far a strand sags or whether a print stays on the bed. That is what the Log tab is for: he writes down how
a print went, and Claude reads it before the next one.

## The parts

`public/js/core` (no page, runs in Node too)
- `gcode.js`: the language. G-code plus variables, formulas, `WHILE`/`IF` (Macro B), `BEAD W H` / `BEAD D` and `E[BEAD]` (the app works
  out the filament), `;LAYER` and `;PRINT material=… nozzle=…`. Unrolls it into moves. What Claude is taught about it is in `prompts/system.md`:
  change both together.
- `sim.js`: lays the moves down one by one on a grid: what each strand lies on (bed, plastic, half over an edge, held from the side,
  air), whether the nozzle's tip, cone, the head or the rods hit what is printed, flow, speeds the axes can hold, time, grams.
- `report.js`: turns that into faults, warnings and notes. The page, Claude and the export all read this one report.
- `machine.js`: the P2S and the plastics. The nozzle sticks out 4.2 mm under the head: that is why curved layers and
  storeys stay under about 4 mm.
- `view.js`: the strands as numbers for the 3D view.

`public/js/gen`: the twelve designs (`index.js` lists them) and, for an STL, the slicer (`slicer.js`) with its tricks. Every
slider end of every design must give a print without a fault (`test/gen.mjs`).

`public/js` (the page): `app.js` ties it together · `viewer.js` 3D · `player.js` the clock · `editor.js` · `generator-ui.js` ·
`check.js` · `log.js` · `claude.js` the talk and its tools · `dialogs.js` · `export.js` the files · `worker.js` runs simulator and
generator beside the page.

`server.js`: the page, the saved work, and the way to Claude (the key never leaves Plint; an own key can be typed in
Settings and stays in that browser). `prompts/` is Claude's text and tools.

## Bambu's start code

Every exported file starts and ends with Bambu's own P2S code (heating, homing, levelling, cleaning), which is a template with
conditions: `template.js` fills it in, checked line by line against a file from the real Bambu Studio (`test/export.mjs`).
Bambu Studio is AGPL and this repo is public, so the code is **not in git**: `scripts/fetch-profiles.mjs` gets it into
`data/strand/profiles.json` (Settings → Fetch again does the same). After a Bambu firmware or Studio update, fetch
again and run the export check. The `.gcode.3mf` opens in Bambu Studio as a sliced plate, or goes on a USB stick.

## Saved in `data/strand`

`work.gz` what is open now, on every device · `versions/` every program that was, by its hash · `projects/` · `log.json` and `pics/` the print
log · `files/` opened STLs · `settings.json` · `profiles.json` Bambu's code · `genuine.json` what the export check compares with.

## Changing it

    docker build -t plint/strand:local apps/strand && plint up strand      # only this app; plint sync rebuilds every stack

`theme/apps/strand.css` and `.js` are served live by Caddy: a change there is seen at the next reload, so keep it in step with the image.

Checks, none of them against the live app (the browser one starts its own server with scratch data and a stand-in for Claude):

    cd apps/strand && npm ci
    docker run --rm -v $PWD:/app:ro -v /opt/plint/data/strand:/data:ro -e DATA=/data -w /app node:22-slim node test/run.mjs
    # a few minutes; or only: node test/run.mjs gcode sim export examples

The browser checks are `test/page.cjs` (its head has the command; groups: look gen claude edit play check export keep log devices hostile phone).
After a change to how a design looks, `scripts/thumbs.cjs` draws the pictures in `public/img` again.

## Key

Claude bills `STRAND_ANTHROPIC_API_KEY` from `.env`, or CNC Studio's key while that is not set. As a measure (2026-12-31, as the settings come):
a lamp shade of 80 mm took four rounds, under five minutes and $0.31; a wire mushroom two rounds and $0.24.
