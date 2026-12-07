package se.plint.gotaku;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Message;
import android.view.KeyEvent;
import android.view.WindowManager;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;

/**
 * gotaku.to on the bedroom TV, run by the stick's remote. The site is built for a mouse, so the arrows
 * are taken here and handed to nav.js (assets), which moves a focus ring between the page's links and
 * buttons; OK clicks. Choosing an episode opens its player as the whole page, where OK pauses, the
 * side arrows seek and Back returns to the episode page. Only gotaku's own pages open; pop-ups never.
 */
public class Main extends Activity {
    static final String HOME = "https://gotaku.to/";

    WebView web;
    String nav;
    volatile String mode = "page";   // what has focus in the page, from nav.js: page, input or player
    final java.util.Map<String, String> kept = new java.util.concurrent.ConcurrentHashMap<>();   // nav.js's notes across pages

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        nav = asset("nav.js");
        WebView.setWebContentsDebuggingEnabled(true);   // Plint reads the page over adb (README: Checks)
        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#0f0e11"));
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setSupportMultipleWindows(true);   // so a pop-up comes to onCreateWindow and is dropped there
        s.setJavaScriptCanOpenWindowsAutomatically(false);
        CookieManager.getInstance().setAcceptCookie(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, true);   // the site's bot check
        web.addJavascriptInterface(new Bridge(), "PlintTV");
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                return !ours(r.getUrl());
            }
            @Override public void onPageStarted(WebView v, String url, Bitmap icon) { mode = "page"; }
            @Override public void onPageCommitVisible(WebView v, String url) { v.evaluateJavascript(nav, null); }
            @Override public void onPageFinished(WebView v, String url) { v.evaluateJavascript(nav, null); }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onCreateWindow(WebView v, boolean dialog, boolean user, Message m) { return false; }
        });
        setContentView(web);
        if (state != null) web.restoreState(state);
        if (web.getUrl() == null) web.loadUrl(HOME);
        web.requestFocus();
    }

    /** gotaku itself and its player; anything else (AniList, MyAnimeList, ads) stays out. */
    static boolean ours(Uri u) {
        String h = u.getHost() == null ? "" : u.getHost();
        return h.equals("gotaku.to") || h.endsWith(".gotaku.to") || h.equals("gotakuplay.nl") || h.endsWith(".gotakuplay.nl");
    }

    @Override public boolean dispatchKeyEvent(KeyEvent e) {
        String k = name(e.getKeyCode());
        if (k == null) return super.dispatchKeyEvent(e);
        boolean typing = mode.equals("input");
        // in a text box the side arrows move the caret and OK brings up the keyboard, as usual
        if (typing && (k.equals("left") || k.equals("right") || k.equals("ok"))) return super.dispatchKeyEvent(e);
        if (k.equals("back")) {
            if (e.getAction() == KeyEvent.ACTION_UP) back();
            return true;
        }
        if (e.getAction() == KeyEvent.ACTION_DOWN) web.evaluateJavascript("window.__plint&&__plint.key('" + k + "'," + e.getRepeatCount() + ")", null);
        return true;
    }

    static String name(int code) {
        switch (code) {
            case KeyEvent.KEYCODE_DPAD_UP: return "up";
            case KeyEvent.KEYCODE_DPAD_DOWN: return "down";
            case KeyEvent.KEYCODE_DPAD_LEFT: return "left";
            case KeyEvent.KEYCODE_DPAD_RIGHT: return "right";
            case KeyEvent.KEYCODE_DPAD_CENTER: case KeyEvent.KEYCODE_ENTER: case KeyEvent.KEYCODE_NUMPAD_ENTER: return "ok";
            case KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE: case KeyEvent.KEYCODE_MEDIA_PLAY: case KeyEvent.KEYCODE_MEDIA_PAUSE: return "playpause";
            case KeyEvent.KEYCODE_MEDIA_FAST_FORWARD: return "right";
            case KeyEvent.KEYCODE_MEDIA_REWIND: return "left";
            case KeyEvent.KEYCODE_BACK: return "back";
            default: return null;
        }
    }

    /** Back: the player returns to its episode page, a page to the one before, the first page to the TV home. */
    void back() {
        if (web.canGoBack()) web.goBack();
        else finish();
    }

    @Override protected void onPause() {
        super.onPause();
        web.evaluateJavascript("window.__plint&&__plint.pause()", null);   // the TV home is not a place to keep playing
        CookieManager.getInstance().flush();
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        web.saveState(out);
    }

    /** Left with Back: the page and its renderer (about 300 MB) go at once, so YouTube and Stremio keep their place
     *  in the stick's 1 GB. Left with Home it stays, paused, to come back to. */
    @Override protected void onDestroy() {
        web.destroy();
        super.onDestroy();
        if (isFinishing()) {
            CookieManager.getInstance().flush();
            android.os.Process.killProcess(android.os.Process.myPid());
        }
    }

    String asset(String name) {
        try (InputStream in = getAssets().open(name)) {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            for (int n; (n = in.read(buf)) > 0; ) b.write(buf, 0, n);
            return b.toString("UTF-8");
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /** What nav.js tells the app: what has focus, whether a film plays (the screen stays on while one does), and
     *  the few notes it keeps from one page to the next. */
    class Bridge {
        @JavascriptInterface public String get(String k) { String v = kept.get(k); return v == null ? "" : v; }
        @JavascriptInterface public void put(String k, String v) { if (v == null || v.isEmpty()) kept.remove(k); else kept.put(k, v); }
        @JavascriptInterface public void mode(String m) { mode = m; }
        @JavascriptInterface public void playing(boolean on) {
            runOnUiThread(() -> {
                if (on) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            });
        }
    }
}
