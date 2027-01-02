# PoE2: a Path of Exile 2 build planner

`https://poe2.<domain>`, stack `poe2`, port 5290. Plan a build on the passive tree, with items and gems, and see how
it fights after every change; lock parts of it and let the search make the rest better; make a guide or a shopping
list; share any of them by link. No login: whoever is on the tailnet can open it and start searches.

**Its code is not here.** It is a private repo of its own, `oxylol/poe2-build-sim`, and this repo is public, so
nothing of it may be copied in. The clone is `data/poe2/app` (branch `main`), with the deploy key
`~/.ssh/poe2sim_deploy` (it can push).

- **Update:** `apps/poe2/build.sh --pull && plint up poe2`. It compiles for up to a quarter of an hour, held to three
  cores and 3 GB. `plint sync` and `plint update` never rebuild it. The version before stays as
  `plint/poe2:previous`; the head of `build.sh` says how to go back to it.
- **Before it goes live:** `tools/site/check/pages.js` (the planner) and `made.js` (a guide and a shopping list) in the
  clone, against a scratch copy (their heads say how).
- **Pictures:** items, gems and the game's own frames come from poe2db.tw and Path of Building, the text font from its
  maker. `scripts/fetch-pictures.py` in the clone gets them into `data/poe2/app/data/pictures` (23 MB, never
  committed); after a game patch run it again, then build.
  Keep the old `index.json` and merge it in: on Plint the script leaves out 43 gems that only items grant.
- **Crafts** gets its prices from poe.ninja and poe2fun.com once an hour; after a restart its rare items take three minutes.
- **The look** is the game's own interface art: `scripts/fetch-ui-art.sh [VERSION]` in the clone gets it out of the
  game's update files (16 s) into the same folder. It belongs to Grinding Gear Games, so it is in no repo and the site
  stays off the open internet.
- **Guides and shopping lists** get the look when the site shows them (`made.css` and `made.js` in the clone's
  `crates/poe2-site/web`); their own templates are left alone, so older ones get it too and copies used elsewhere stay plain.
- **What people save** is in `data/poe2/site-files` (in Kopia's backup): `builds/`, and `jobs/` for 60 days.
- **Changing a page:** the pages are plain files in the clone's `crates/poe2-site/web`; `POE2_WEB=<that folder>` makes a
  scratch server read them from disk. A piece of the game's art that is not there
  yet: add its name to `scripts/ui-art/wanted.txt`.
- **A search** uses every core that nothing else wants (`cpu_shares`), one at a time, and about 2.5 GB.
