package se.plint.music;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.media.MediaMetadata;
import android.media.session.MediaSession;
import android.media.session.PlaybackState;
import android.os.IBinder;

/**
 * Keeps the app alive while music plays (a media-playback foreground service, so Android neither
 * freezes nor kills it when the screen goes to YouTube), and holds the media session that the remote's
 * play/pause key and Android's own "what is playing" reach.
 */
public class PlaybackService extends Service {
    static MediaSession session;
    static boolean foreground;
    static String line = "Plint Spotify";

    static MediaSession session(Context c) {
        if (session == null) {
            session = new MediaSession(c, "PlintSpotify");
            session.setCallback(new MediaSession.Callback() {
                @Override public void onPlay() { Native.onMedia(1, 0); }
                @Override public void onPause() { Native.onMedia(2, 0); }
                @Override public void onSkipToNext() { Native.onMedia(3, 0); }
                @Override public void onSkipToPrevious() { Native.onMedia(4, 0); }
                @Override public void onSeekTo(long pos) { Native.onMedia(5, pos); }
                @Override public void onStop() { Native.onMedia(6, 0); }
            });
            session.setActive(true);
        }
        return session;
    }

    static synchronized void update(Context c, String title, String artist, String album, long dur, long pos, boolean playing) {
        MediaSession s = session(c);
        s.setMetadata(new MediaMetadata.Builder()
                .putString(MediaMetadata.METADATA_KEY_TITLE, title)
                .putString(MediaMetadata.METADATA_KEY_ARTIST, artist)
                .putString(MediaMetadata.METADATA_KEY_ALBUM, album)
                .putLong(MediaMetadata.METADATA_KEY_DURATION, dur)
                .build());
        s.setPlaybackState(new PlaybackState.Builder()
                .setActions(PlaybackState.ACTION_PLAY | PlaybackState.ACTION_PAUSE | PlaybackState.ACTION_PLAY_PAUSE
                        | PlaybackState.ACTION_SKIP_TO_NEXT | PlaybackState.ACTION_SKIP_TO_PREVIOUS | PlaybackState.ACTION_SEEK_TO)
                .setState(playing ? PlaybackState.STATE_PLAYING : PlaybackState.STATE_PAUSED, pos, playing ? 1f : 0f)
                .build());
        line = title + " · " + artist;
        if (playing && !foreground) {
            c.startForegroundService(new Intent(c, PlaybackService.class));
            foreground = true;
        } else if (!playing && foreground) {
            c.stopService(new Intent(c, PlaybackService.class));
            foreground = false;
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel("play", "Playing", NotificationManager.IMPORTANCE_LOW));
        Notification n = new Notification.Builder(this, "play")
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setContentTitle("Plint Spotify")
                .setContentText(line)
                .setStyle(new Notification.MediaStyle().setMediaSession(session(this).getSessionToken()))
                .build();
        startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK);
        return START_NOT_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
