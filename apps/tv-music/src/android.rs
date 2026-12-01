//! The Android side of the app: the media session's keys into the backend, what plays out to the session
//! (and so to the remote's play/pause key, the notification and `plint tv`), and going to the background.
//! The Java half is android/java/se/plint/music. Elsewhere these do nothing.
use crate::backend::Request;
use crate::model::PlayerState;
use std::sync::Mutex;
use std::sync::mpsc::Sender;

static MEDIA: Mutex<Option<Sender<Request>>> = Mutex::new(None);

/// Where the media session's keys go.
pub fn set_sender(tx: Sender<Request>) {
    *MEDIA.lock().unwrap() = Some(tx);
}

#[cfg_attr(not(target_os = "android"), allow(dead_code))]
fn media(action: i32, arg: i64) {
    let r = match action {
        1 => Request::Resume,
        2 | 6 => Request::Pause,
        3 => Request::Next,
        4 => Request::Prev,
        5 => Request::Seek(arg.max(0) as u32),
        _ => return,
    };
    if let Some(tx) = MEDIA.lock().unwrap().as_ref() {
        let _ = tx.send(r);
    }
}

#[cfg(target_os = "android")]
mod imp {
    use jni::objects::{GlobalRef, JClass, JObject, JValue};
    use jni::sys::{jint, jlong};
    use jni::{JNIEnv, JavaVM};
    use std::sync::OnceLock;

    static CLASS: OnceLock<GlobalRef> = OnceLock::new();

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_se_plint_music_Native_onMedia(_env: JNIEnv, _c: JClass, action: jint, arg: jlong) {
        super::media(action, arg);
    }

    /// Run `f` with a JNI env and the app's `Native` class (found through the activity's class loader,
    /// as a thread Rust started cannot see the app's classes by name).
    fn with_native(f: impl FnOnce(&mut JNIEnv, &JClass) -> jni::errors::Result<()>) {
        let ctx = ndk_context::android_context();
        let Ok(vm) = (unsafe { JavaVM::from_raw(ctx.vm().cast()) }) else { return };
        let Ok(mut env) = vm.attach_current_thread() else { return };
        let class = match CLASS.get() {
            Some(c) => c,
            None => {
                let found = (|| -> jni::errors::Result<GlobalRef> {
                    let activity = unsafe { JObject::from_raw(ctx.context().cast()) };
                    let loader = env.call_method(&activity, "getClassLoader", "()Ljava/lang/ClassLoader;", &[])?.l()?;
                    let name = env.new_string("se.plint.music.Native")?;
                    let cls = env.call_method(&loader, "loadClass", "(Ljava/lang/String;)Ljava/lang/Class;", &[JValue::Object(&name)])?.l()?;
                    env.new_global_ref(cls)
                })();
                match found {
                    Ok(g) => CLASS.get_or_init(|| g),
                    Err(e) => {
                        log::error!("android: no Native class: {e}");
                        let _ = env.exception_clear();
                        return;
                    }
                }
            }
        };
        let cls: &JClass = class.as_obj().into();
        if let Err(e) = f(&mut env, cls) {
            log::error!("android: {e}");
            let _ = env.exception_describe();
            let _ = env.exception_clear();
        }
    }

    pub fn now_playing(title: &str, artist: &str, album: &str, dur: i64, pos: i64, playing: bool) {
        with_native(|env, cls| {
            let (t, a, al) = (env.new_string(title)?, env.new_string(artist)?, env.new_string(album)?);
            env.call_static_method(
                cls,
                "playing",
                "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;JJZ)V",
                &[JValue::Object(&t), JValue::Object(&a), JValue::Object(&al), JValue::Long(dur), JValue::Long(pos), JValue::Bool(playing as u8)],
            )?;
            Ok(())
        });
    }

    pub fn leave() {
        with_native(|env, cls| env.call_static_method(cls, "leave", "()V", &[]).map(|_| ()));
    }
}

/// Tell Android what plays (a new song, play, pause, a seek).
pub fn now_playing(s: &PlayerState) {
    #[cfg(target_os = "android")]
    if let Some(t) = &s.track {
        imp::now_playing(&t.name, &t.artist_names(), &t.album.0, t.duration_ms as i64, s.position_now() as i64, s.playing);
    }
    #[cfg(not(target_os = "android"))]
    let _ = s;
}

/// Back on the rail with nothing open: the app goes to the background and keeps playing.
pub fn leave() {
    #[cfg(target_os = "android")]
    imp::leave();
}
