librespot-core 0.8.0 (MIT, https://github.com/librespot-org/librespot), unchanged but for one line in
`src/config.rs`: `OS` is "linux" on Android, so the stick signs in the way Plint does (see the comment there).
Used through `[patch.crates-io]` in `../../Cargo.toml`. On a librespot upgrade: copy the new crate here and
make the same change again.
