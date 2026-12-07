# Gotaku on the TV

gotaku.to (free anime, sub and dub; an outside site, not Plint's) on the bedroom TV stick, run by its
remote. Behind the GOTAKU tile of the TV home (`apps/tv-home`). Filip's choice, 2026-12-07: an app of
Plint's own that makes the site work with the arrows, rather than a pointer or the stick's browser.

An Android app of one screen, `se.plint.gotaku`, about 20 KB: the stick's own WebView (Chromium 158)
showing the site, plus `assets/nav.js`, put into every page it shows.

## What the remote does

- **On the site's pages**: the arrows move a ring to the nearest link, button or card that way; OK
  clicks. A card (picture and title) is one stop. The bar pinned to the top (Home, Browse, Search,
  Sign in) is reached by going up from the top of a page. With nothing more that way, up and down
  scroll the page.
- **Search**: OK on the box brings up the keyboard (or its mic); Back puts the keyboard away, and down
  goes into the results.
- **Choosing an episode** (a card, an episode in the list, Next episode) opens its player as the
  whole screen and it starts. On an episode page reached with Back, the player is a box marked
  OK ▶ PLAY.
- **In the player**: OK pauses and plays, left and right go 10 s (30 s while held), up presses the
  player's skip-intro button when it shows one, the remote's media keys work too. A bar with the
  time shows for a few seconds after a key and while paused. At the end, or with Back, it returns to
  the episode page with Next episode in focus.
- **Back** on the first page leaves for the TV home and frees the app's memory (about 300 MB with the
  page open), so YouTube and Stremio keep their place. **Home** leaves it paused, to come back to.

Only gotaku.to and its player (gotakuplay.nl) open; links elsewhere (AniList, MyAnimeList) and
pop-ups do nothing. The screen stays on only while a film plays.

How it works, for whoever touches it: the site's own copy of the player is kept blank (it would play
behind the menus), and the player is opened from its address instead. The site switches episodes by
message to that player, not by a new address, so a new episode on the same page reloads the page to get
its player. The site empties `sessionStorage` as it loads, so the few notes `nav.js` keeps from page
to page are kept by the app (`PlintTV.get/put`).

## Measured on the stick (2026-12-07)

1080p H.264 (1920x832 for a 2.39:1 film) through the stick's hardware decoder, no dropped frames once
playing (17 while it starts). From OK on a card to the picture about 4 s. Cold start of the app to the
site's first picture about 6 s. A key is handled in about 30 ms.

Not checked: signing in to Gotaku (its Cloudflare check runs in a frame the ring cannot enter; if it
asks for a click, that cannot be done with the remote), Watch Together, Community.

## Build and install

```
apps/tv-gotaku/build.sh             → data/tv/plint-gotaku.apk
apps/tv-gotaku/build.sh --install   and put it on the stick
```

The same tools and the same key as the TV home (`data/tv/home.keystore`); see its README.

## Checks

- `test/keys.js` and `test/episode.js` drive `nav.js` against the live site in a desktop browser
  (their heads say how). That browser cannot play the film (no H.264), so playback is checked on the stick.
- On the stick, by its page rather than the screen (`plint tv screen` cannot read a WebView): the app
  allows page inspection over adb, and `test/stick.sh` connects to it (its head says how). Tests on the
  TV only when it is free, and muted (`apps/tv-music/test/mute.sh on|off`).
- If the site changes its layout and the ring goes wrong, the place to look is `candidates()` and
  `score()` in `nav.js`.
