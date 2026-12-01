# Plint Spotify (TV)

A fast Spotify app for the bedroom TV stick (Strong Leap-Una: Android 14, 32-bit, 960 MB, low-RAM),
in Rust, driven by the stick's remote. It replaces the official Spotify TV app, which lags on this stick
(its Java garbage collector on the low-RAM heap). Filip's choices (2026-12-01): Spotify's look; build
playlists & Liked Songs, Home & Made for you, and Search first; podcasts not now; the official app stays
installed as a backup. The list it is built and checked against: `.scratch/spec-tv-spotify.md`.

**Status (2026-12-02):** the screens run on the stick with sample data; the Spotify side (`spotify.rs`)
and the media session (`android/java`) are written. The media session is checked on the stick with sample
data; the Spotify side has not run yet: it waits for the one-time sign-in.

## How it is put together

- `src/ui/` the screens, drawn with egui's painter at a fixed 1280×720: a rail (Search, Home, Library),
  the screen, the playing song in a bar, Now Playing over everything. `feed.rs` is the one focus model
  every screen uses (a vertical list of blocks: header, buttons, shelves of covers, song rows).
- `src/backend.rs` requests out, events back; `src/sample.rs` is the sample backend (data and a pretend
  player). `src/images.rs` fetches and shrinks covers on two threads.
- `src/spotify.rs` the Spotify backend: the Web API (Filip's developer app) for library, albums,
  artists, search, saving and the queue; librespot's session for playback (Connect device "Bedroom TV"),
  Spotify's own playlists, the library's folders, and Home's Made for you / top mixes (the private Home
  query, from Spotifast, MIT). `src/audio.rs` the sound: AAudio on the stick, a silent meter elsewhere.
- `android/` the manifest and a little Java: `Main` (the NativeActivity), `PlaybackService` (a
  media-playback foreground service with the media session, so it plays on behind YouTube and the remote's
  play/pause key reaches it), `Native` (the calls to and from Rust, `src/android.rs`).
- Test switches on the stick: files named `sample` (sample data) and `silent` (zeros) in
  `/sdcard/Android/data/se.plint.music/files/`; sign-in files pushed there are taken in on start.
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

Tests on the TV are muted, always (Filip's rule): `.scratch/tv-music-probe/mute.sh on|off` turns the stick's
HDMI volume to 0 with the volume keys (the shell's volume command is refused on this Android) and the key
clicks off, and puts both back.

Measured on the stick with sample data (2026-12-02): first picture 0.6 s, settled 2.7 s (official app
1.7 s / 13-16 s); keys answered in 110 ms, no late frames (official 133 ms, 13-18% late); 50 MB
(official 110 MB).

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

Unofficial, like Spotifast's built-in player: Spotify can refuse librespot for a while ("audio key"),
and its private requests (Made for you, Spotify's own playlists) can change without notice.
