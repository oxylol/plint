package se.plint.music;

import android.os.Bundle;

/** The app's one activity: Rust draws in it (NativeActivity); this adds what Rust asks of Android. */
public class Main extends android.app.NativeActivity {
    static Main current;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        current = this;
        Native.app = getApplicationContext();
    }

    @Override
    protected void onDestroy() {
        if (current == this) current = null;
        super.onDestroy();
    }

    /** Back on the rail with nothing open: to the background, still playing (called from Rust). */
    public void leave() {
        runOnUiThread(() -> moveTaskToBack(true));
    }
}
