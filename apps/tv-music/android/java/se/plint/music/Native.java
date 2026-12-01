package se.plint.music;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;

/** Calls between Rust and Android. Rust calls the static methods; Android's media keys call onMedia. */
public final class Native {
    static Context app;

    // NativeActivity opens libmain.so itself, but Java finds native methods only in libraries it loaded
    static { System.loadLibrary("main"); }

    /** Implemented in Rust (src/android.rs): 1 play, 2 pause, 3 next, 4 previous, 5 seek to arg ms, 6 stop. */
    static native void onMedia(int action, long arg);

    /** What plays now, for the media session (the remote's play/pause key, plint tv) and the notification. */
    public static void playing(String title, String artist, String album, long durationMs, long positionMs, boolean playing) {
        // Rust calls from its own thread; the media session wants the main one
        if (app != null) MAIN.post(() -> PlaybackService.update(app, title, artist, album, durationMs, positionMs, playing));
    }

    static final Handler MAIN = new Handler(Looper.getMainLooper());

    public static void leave() {
        Main m = Main.current;
        if (m != null) m.leave();
    }
}
