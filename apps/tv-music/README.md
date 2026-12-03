# Plint Spotify (TV)

A fast Spotify app for the bedroom TV stick (Strong Leap-Una: Android 14, 32-bit, 960 MB, low-RAM),
in Rust, driven by the stick's remote. It replaces the official Spotify TV app, which lags on this stick
(its Java garbage collector on the low-RAM heap). Filip's choices (2026-12-01): Spotify's look; build
playlists & Liked Songs, Home & Made for you, and Search first; podcasts not now; the official app stays
installed as a backup. The list it is built and checked against: `.scratch/spec-tv-spotify.md`.

**Status (2026-12-02):** live on the stick, signed in as Filip, behind the SPOTIFY tile of the home screen
(`apps/tv-home`). Checked there with his real account, muted: Home, Library, Liked Songs, Discover Weekly,
Blends, album and artist pages, search, playing, the remote's play/pause key, playing on behind the home
screen, Now Playing (pause, next, seek, shuffle, repeat, like), the queue, autoplay after an album, and
Spotify Connect (paused, played and skipped from outside), and synced lyrics (below). Not checked: Connect from his phone (the same
calls, from his phone's app).

## How it is put together

- `src/ui/` the screens, drawn with egui's painter at a fixed 1280×720: a rail (Search, Home, Library),
  the screen, the playing song in a bar, Now Playing over everything. `feed.rs` is the one focus model
  every screen uses (a vertical list of blocks: header, buttons, shelves of covers, song rows).
- `src/ui/lyrics.rs` the lyrics, full screen from Now Playing's Lyrics button (Filip's pick): Spotify's own
  (Musixmatch, over librespot's session), the line being sung lit, Up/Down to look, OK to jump the song
  there, Left/Right 10 s. They follow the sound as heard: librespot's position runs about half a second ahead
  on the stick (the buffer), so `audio::sound_delay_ms` is taken off. Songs Spotify has no lyrics for say so;
  lyrics without timing are shown whole.
- `src/backend.rs` requests out, events back; `src/sample.rs` is the sample backend (data and a pretend
  player). `src/images.rs` fetches and shrinks covers on two threads.
- `src/spotify.rs` the Spotify backend: the Web API (Filip's developer app) for library, albums,
  artists, search, saving and the queue; librespot's session for playback (Connect device "Plint Spotify", his name for it),
  Spotify's own playlists, the library's folders, and Home's Made for you / top mixes (the private Home
  query, from Spotifast, MIT). `src/audio.rs` the sound: AAudio on the stick, a silent meter elsewhere.
  When the connection is lost (the network drops, Spotify closes it; seen 2026-12-02, after which every
  key said "Internal error { channel closed }" until a restart) a new one is made at once, then after 2, 5,
  10 and every 30 s; what plays stops, and keys pressed meanwhile run once it is back (within 20 s).
  `desk --spotify` on Plint is its own Connect device, "Plint Spotify (test on Plint)": the stick's id from
  two places would throw the stick off.
- `android/` the manifest and a little Java: `Main` (the NativeActivity), `PlaybackService` (a
  media-playback foreground service with the media session, so it plays on behind YouTube and the remote's
  play/pause key reaches it), `Native` (the calls to and from Rust, `src/android.rs`).
- Test switches on the stick: files named `sample` (sample data) and `silent` (zeros) in
  `/sdcard/Android/data/se.plint.music/files/`, read at start; sign-in files pushed there are taken in on
  start and deleted. Every remote key logs where the focus went (`adb logcat -s plintmusic`, `focus: …`), so
  the app can be driven from Plint as text.
- `vendor/librespot-core`: librespot-core with one line changed, so the stick signs in the way Plint does
  (`vendor/librespot-core/PLINT.md`). Without it Connect fails on the stick (login5: BAD_REQUEST).
- `tools/login` the one-time sign-in, run on Plint (below).

Fonts: Figtree (OFL, `assets/OFL.txt`), then egui's own; on the stick Android's Roboto for Cyrillic.

## Build, test, install

```sh
apps/tv-music/test/run.sh            # the screens on Plint: sample data, a virtual screen, key scripts
apps/tv-music/build.sh [--install]   # the app for the stick → data/tv-music/plint-music.apk
```

`test/*.txt` are the scripts (keys, `expect` on what has focus, `shot` screenshots to /tmp/tv-music-shots).
Rust and the NDK: rustup's `armv7-linux-androideabi` target and the NDK next to tv-home's SDK on the array
(`/mnt/storage/plint/tv-home/sdk/ndk`); build output in `/mnt/storage/plint/tv-music/target`.

Tests on the TV are muted, always (Filip's rule): `apps/tv-music/test/mute.sh on|off` turns the stick's
HDMI volume to 0 with the volume keys (the shell's volume command is refused on this Android) and the key
clicks off, and puts both back.

Measured on the stick with his account (2026-12-02): cold start, first picture 0.3-0.5 s, settled 2.0-2.7 s
(official app 1.7 s / 13-16 s); back to it from the home screen 35-45 ms; each key animates at a steady
17 ms a frame, none late (official 13-18% late); 68 MB (official 110 MB). While music plays the screen
redraws twice a second for the progress bar, and `plint tv smooth` counts that frame as the key's answer
and the gap after it as late (about 15%): read the frames themselves, not its summary.

## Sign-in (once)

Two approvals, both on Spotify's own site; the address the browser lands on (127.0.0.1, which fails to
load on a phone) carries a one-time code that Filip copies back:

```sh
T=/mnt/storage/plint/tv-music/target/release/tv-music-login
$T url playback              # librespot's client: playing music
$T url webapi <client-id>    # Filip's own Spotify developer app: library, search, saving
$T code playback '<address>' # → data/tv-music/cache/credentials.json
$T code webapi '<address>'   # → data/tv-music/webapi.json
```

The two files are then pushed to the stick (above, test switches). The Web API refresh token turns over
when it is used, so once the stick has used it, Plint's copy in `data/tv-music/webapi.json` is stale: tests
on Plint (`desk --spotify`) need a sign-in of their own, not that file, or the two will fight over it.

What Spotify refuses Filip's developer app (new apps, 2026): several songs at once (`/tracks?ids=`), an
artist's top tracks, the per-kind library checks (`/me/tracks/contains`, `/me/albums/contains`),
following playlists without a playlist-modify sign-in, more than 10 releases a page. The app goes round
them: songs and top tracks over librespot's session, saves and checks with `/me/library`, releases 10 at a
time, no follow button on playlist pages. "Play next" is the same as "Add to queue" (the Web API only adds
at the end), and the queue cannot tell songs added by hand from what follows.

Unofficial, like Spotifast's built-in player: Spotify can refuse librespot for a while ("audio key"),
and its private requests (Made for you, Spotify's own playlists) can change without notice.
