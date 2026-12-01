#!/usr/bin/env bash
# Build the TV app into data/tv-music/plint-music.apk.   apps/tv-music/build.sh [--install]
# Rust for the stick (armv7, the NDK on the array) and a little Java (android/java: the media session),
# packaged with Google's build tools in a JDK container
# (the same SDK as apps/tv-home). The signing key is made once and kept in data/tv-music: updates need it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLINT_DIR="${PLINT_DIR:-/opt/plint}"
out="$PLINT_DIR/data/tv-music"
sdk=/mnt/storage/plint/tv-home/sdk
NDK=$sdk/ndk/27.2.12479018
TC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
export CARGO_TARGET_DIR=/mnt/storage/plint/tv-music/target
export CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_LINKER=$TC/armv7a-linux-androideabi30-clang
export CC_armv7_linux_androideabi=$TC/armv7a-linux-androideabi30-clang
export CXX_armv7_linux_androideabi=$TC/armv7a-linux-androideabi30-clang++
export AR_armv7_linux_androideabi=$TC/llvm-ar
(cd "$here" && "$HOME/.cargo/bin/cargo" build --release --lib --target armv7-linux-androideabi -q)
so=$CARGO_TARGET_DIR/armv7-linux-androideabi/release
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$here:/src:ro" -v "$out:/out" -v "$sdk:/sdk" -v "$so:/so:ro" \
  eclipse-temurin:17-jdk-jammy bash -euc '
    bt=/sdk/build-tools/34.0.0; android=/sdk/platforms/android-34/android.jar
    cd "$(mktemp -d)"
    $bt/aapt2 link -o app.apk -I $android --manifest /src/android/AndroidManifest.xml
    javac -source 8 -target 8 -Xlint:-options -cp $android -d classes $(find /src/android/java -name "*.java")
    $bt/d8 --release --lib $android --min-api 30 --output . $(find classes -name "*.class")
    $bt/aapt add app.apk classes.dex >/dev/null
    mkdir -p lib/armeabi-v7a && cp /so/libmain.so lib/armeabi-v7a/ && $bt/aapt add app.apk lib/armeabi-v7a/libmain.so >/dev/null
    $bt/zipalign -f -p 4 app.apk aligned.apk
    [ -f /out/music.keystore ] || keytool -genkeypair -keystore /out/music.keystore -storepass android -keypass android \
      -alias plint -keyalg RSA -keysize 2048 -validity 10000 -dname CN=Plint 2>/dev/null
    $bt/apksigner sign --ks /out/music.keystore --ks-pass pass:android --out /out/plint-music.apk aligned.apk
    rm -f /out/plint-music.apk.idsig
  '
ls -l "$out/plint-music.apk"
[[ "${1:-}" != --install ]] || "$PLINT_DIR/bin/plint" tv install "$out/plint-music.apk"
