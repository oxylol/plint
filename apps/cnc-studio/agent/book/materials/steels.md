# Steels

## Beat built-up edge in low-carbon steel with speed, feed and a sharp edge
- **Rule:** Low-carbon and structural steels (S235JR, S355J2 and other grades under about 0.25 % C) smear and make long, sticky chips: use a high cutting speed, the highest feed the finish allows, sharp positive edges with thin coatings, and on the lathe a depth of cut close to or above the nose radius; a wiper insert keeps the finish at high feed.
- **Why:** Sandvik: in low-carbon steel adhesive wear builds up an edge and chips break poorly; a higher cutting speed leaves the built-up-edge range and a higher feed breaks and steers the chip.
- **In CNC Studio:** Treat system.md's steel row (mill Vc 140, lathe Vc 220) as the floor for side milling and turning, not the ceiling, for S235/S355 (full slots run slower: "Choose the steel cutting speed by the width of cut"). Sandvik's depth of cut is stricter than the craft check, which only flags ap below a quarter of the nose radius: rough S355 with ap of at least R (0.8 mm or more with an R0.8 insert), and finish thin stock with a smaller nose radius instead of a skim.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/materials/workpiece-materials | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-do-turning-in-different-materials

## Know the condition of C45E (SS 1672): about 165-240 HB
- **Rule:** C45E (1.1191, SS 1672, about AISI 1045) is a medium-carbon steel that machines well. Ovako lists it at 165-220 HB as standard bar, below 230 HB as rolled and 185-240 HB quenched and tempered (+QT), and also sells a calcium-treated M-steel variant (Imatra 4M) for less tool wear and better chip control. Every condition stays inside the 125-275 HB band where Haas gives the same end mill data, so the normal steel data apply to all of them.
- **Why:** Hardness decides the cutting data, and C45E stays below the 300-350 HB class of hardened and tempered alloy steel (next entry). M-treatment turns hard oxide inclusions into softer ones that wear the edge less and makes the hot chips curl and break.
- **In CNC Studio:** System.md's steel row (S355, C45) applies as is. Write grade and condition in a plain comment, e.g. `(MATERIAL C45E +QT / SS 1672)`, and in the summary.
- **Source:** https://steelnavigator.ovako.com/steel-grades/c45 | https://haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/milling/end_mills/speeds-and-feeds/End%20Mills_03-3136%20to%2003-3155,%20HTM,%20Speeds%20and%20Feeds,%20Metric.pdf

## Slow down for hardened and tempered 42CrMo4 (SS 2244) above 300 HB
- **Rule:** 42CrMo4 (1.7225, SS 2244, about AISI 4140) as +QT bar is 300-350 HB at Ø25-40, 270-320 HB at Ø40-100 and 240-280 HB at Ø100-160; soft annealed (+A) it is about 241 HB. At 300-350 HB Haas keeps the slotting speed (84 m/min) but drops heavy side milling from 152 to 122 m/min and the feed per tooth by about a fifth to a quarter. Use an AlTiN-type coated carbide end mill.
- **Why:** Sandvik: in hardened low-alloy steel crater and flank wear dominate and the extra heat can plastically deform the edge; Harvey lists AlTiN for alloy steels and other ferrous materials.
- **In CNC Studio:** For 42CrMo4 +QT go below system.md's steel row: about Vc 120 in side milling (85 in full slots) with fz 20-25 % under the steel values, and say you did so. +A (soft annealed) bar takes the normal steel data. Name the condition in the comment and the summary.
- **Source:** https://steelnavigator.ovako.com/steel-grades/42crmo4 | https://haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/milling/end_mills/speeds-and-feeds/End%20Mills_03-3136%20to%2003-3155,%20HTM,%20Speeds%20and%20Feeds,%20Metric.pdf | https://www.sandvik.coromant.com/en-gb/knowledge/materials/workpiece-materials | https://www.harveytool.com/resources/tool-coatings

## Choose the steel cutting speed by the width of cut
- **Rule:** For a carbide end mill in plain and low-alloy steel (125-275 HB), Haas's starting data are about Vc 84 m/min in a full slot (ae 1 x D, ap 1 x D), 152 m/min in heavy side milling (ae 0.5 x D, ap 1.5 x D) and 198 m/min in peel milling (ae 0.08 x D, ap 2 x D), with fz on a Ø10 rising from about 0.048 to 0.056 to 0.079 mm/tooth. Data depend on the tool series: Haas's premium HTPM end mills start at 168 m/min even in slots, so take the tool maker's own table when there is one.
- **Why:** In the maker's tables the full-width slot is the heaviest, hottest cut and gets the lowest speed and feed; a narrow, deep pass lets both rise. Haas also says to halve depth and feed for long-flute or long-reach tools.
- **In CNC Studio:** This refines system.md's single steel figure (mill Vc 140): use about 85 for slots, 140-150 for side milling near half the diameter, 190 for narrow adaptive-style passes. Read ae and ap per line from the report's engagement (`inspect_part` with query "engagement") and set S for each kind of toolpath.
- **Source:** https://haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/milling/end_mills/speeds-and-feeds/End%20Mills_03-3136%20to%2003-3155,%20HTM,%20Speeds%20and%20Feeds,%20Metric.pdf | https://haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/milling/end_mills/speeds-and-feeds/End%20Mills,%2003-3076%20to%203095,%20HTPM,%20Speeds%20and%20Feeds,%20Metric.pdf

## Rough steel dry with coated milling inserts
- **Rule:** When face or shoulder milling steel with coated carbide inserts, consider running without cutting fluid, especially in roughing, and place the cutter so the chip is not thick where each insert leaves the cut.
- **Why:** Sandvik's milling advice for steel: consider dry machining, especially roughing, and avoid a large chip thickness at exit; in the same guide dry running is the remedy for thermal cracks in the edge (stainless, cast iron).
- **In CNC Studio:** System.md's tool block gives every tool `M08`; for an indexable face or shoulder mill roughing steel you may leave it out and say why in a comment (`(DRY - INSERTS)`). Keep M08 for the other tools as system.md says.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials

## Treat steel above 45 HRC as a different job
- **Rule:** Hardened steel (ISO H, about 45-65 HRC) is not covered by the steel defaults: mill it light and fast (small ae and ap, an extra close-pitch cutter, relatively high Vc, or trochoidal paths), dry, with positive, sharp tools; turn it with CBN above about 55 HRC and with ceramics or carbide below that.
- **Why:** Sandvik: abrasive flank wear and high cutting forces dominate in hardened steel; a small engagement keeps forces and heat low, and trochoidal milling allows high table feed at low force and temperature.
- **In CNC Studio:** System.md's steel row does not apply. When the user says "härdat" or gives a hardness above 45 HRC, say the defaults are for soft steel, keep a small ae all along (check it in the engagement report), and say the cutting data must come from the tool maker for that hardness.
- **Source:** https://www.sandvik.coromant.com/en-gb/knowledge/milling/milling-different-materials | https://www.sandvik.coromant.com/en-gb/knowledge/materials/workpiece-materials | https://www.sandvik.coromant.com/en-gb/knowledge/general-turning/how-to-do-turning-in-different-materials
