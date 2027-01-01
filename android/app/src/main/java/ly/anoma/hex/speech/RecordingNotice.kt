package ly.anoma.hex.speech

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.drawable.Icon
import android.os.IBinder
import android.os.PowerManager
import ly.anoma.hex.R

/** What the notice says: the microphone records, the phone has muted it, or it is closed and the words are written. */
internal enum class NoticeState { Recording, Muted, Writing }

/** Whether a recording goes on when the keyboard goes away (a locked screen, another app): only while the person can
 * see that it records, so only with Android's notice up, and only when the person started it. Voice only records as it
 * opens: that one, like one without the notice, ends as ✓ does when the keyboard goes away, unless its bar was tapped. */
internal fun recordingGoesOn(place: DictationPlace, noticeShown: Boolean, byItself: Boolean) =
    place == DictationPlace.Keyboard && noticeShown && !byItself

/** Whether a recording that went on behind Android's notice has lost permission to show it, and must stop. */
internal fun noticeBlocked(shown: Boolean, allowed: Boolean) = shown && !allowed

/** Android's notice while the keyboard records and writes, with a Stop button, also on the locked screen. It comes up
 * with the recording, while the keyboard is on screen: Android gives a service the microphone only then, and keeps it
 * for as long as the service runs. All calls on the main thread. */
internal object RecordingNotice {
    private const val CHANNEL = "recording"
    private const val ID = 1
    const val STOP = "stop"

    private var owner: Any? = null
    private var finish: (() -> Unit)? = null
    private var since = 0L
    var state = NoticeState.Recording
        private set
    /** The notice is up and Android keeps the microphone open behind it. */
    @Volatile var shown = false
        private set

    private fun manager(context: Context) = context.getSystemService(NotificationManager::class.java)

    /** Whether the person lets Hex show the notice. */
    fun allowed(context: Context): Boolean {
        val manager = manager(context) ?: return false
        return manager.areNotificationsEnabled() &&
            manager.getNotificationChannel(CHANNEL)?.importance != NotificationManager.IMPORTANCE_NONE
    }

    /** [who]'s recording or writing goes on in [now]; [stop] ends the recording as ✓ does. */
    fun show(context: Context, who: Any, now: NoticeState, stop: () -> Unit) {
        if (owner !== who || state == NoticeState.Writing && now != NoticeState.Writing) since = System.currentTimeMillis()
        val fresh = owner !== who
        if (fresh && now == NoticeState.Writing) return
        val same = !fresh && state == now
        owner = who; finish = stop; state = now
        if (!allowed(context)) {
            if (noticeBlocked(shown, false) && now != NoticeState.Writing) {
                end(context, who)
                stop()
            }
            return
        }
        if (same) return
        // Not startForegroundService: a dictation may be over before the service starts, which that call punishes with
        // a crash. The keyboard is on screen here, so Android allows the plain start.
        if (!shown) try { context.startService(Intent(context, RecordingService::class.java)) } catch (_: RuntimeException) {}
        else manager(context)?.notify(ID, build(context))
    }

    /** Stops [who]'s recording if Android's settings blocked Hex's notice while it ran, so it never records unseen. */
    fun checkAllowed(context: Context, who: Any): Boolean {
        if (owner !== who || state == NoticeState.Writing || !noticeBlocked(shown, allowed(context))) return true
        val stop = finish
        end(context, who)
        stop?.invoke()
        return false
    }

    fun muted(context: Context, who: Any, muted: Boolean) {
        if (owner !== who || state == NoticeState.Writing) return
        show(context, who, if (muted) NoticeState.Muted else NoticeState.Recording, finish ?: return)
    }

    fun end(context: Context, who: Any) {
        if (owner !== who) return
        owner = null; finish = null; shown = false; state = NoticeState.Recording
        context.stopService(Intent(context, RecordingService::class.java))
    }

    fun stopTapped() { finish?.invoke() }

    /** Puts [service] in the foreground, or stops it when there is nothing to show or Android refuses. */
    fun raise(service: Service): Boolean {
        if (!allowed(service)) return false
        // Up already, swiped away perhaps: posted again. Asking for the microphone again from the background would be refused.
        if (shown && owner != null) { manager(service)?.notify(ID, build(service)); return true }
        shown = owner != null && try {
            service.startForeground(ID, build(service), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
            true
        } catch (_: RuntimeException) { false }
        return shown
    }
    /** The service is gone. When Android took it from a running recording, that ends as with ✓: unseen it doesn't go on. */
    fun lowered() {
        val taken = shown && owner != null
        shown = false
        if (taken) finish?.invoke()
    }

    private fun build(context: Context): Notification {
        // Without sound, vibration or a drop over the app, for every dictation has it. Not a "low" channel: Android folds
        // those to an icon under other apps' notices, and Stop would be a step further away.
        manager(context)?.createNotificationChannel(NotificationChannel(CHANNEL, context.getString(R.string.recording_channel),
            NotificationManager.IMPORTANCE_DEFAULT).apply { setSound(null, null); enableVibration(false); enableLights(false)
            setShowBadge(false); lockscreenVisibility = Notification.VISIBILITY_PUBLIC })
        fun tap(action: String?) = PendingIntent.getService(context, if (action == null) 0 else 1,
            Intent(context, RecordingService::class.java).setAction(action), PendingIntent.FLAG_IMMUTABLE)
        val writing = state == NoticeState.Writing
        val text = context.getString(when (state) {
            NoticeState.Recording -> R.string.recording_goes_on
            NoticeState.Muted -> R.string.recording_muted
            NoticeState.Writing -> R.string.recording_writing_detail
        })
        return Notification.Builder(context, CHANNEL)
            .setSmallIcon(R.drawable.ic_mic)
            .setContentTitle(context.getString(if (writing) R.string.recording_writing else R.string.recording_title))
            .setContentText(text).setStyle(Notification.BigTextStyle().bigText(text))
            .setWhen(since).setShowWhen(!writing).setUsesChronometer(!writing)
            .setOngoing(true).setOnlyAlertOnce(true).setCategory(Notification.CATEGORY_SERVICE)
            // Says nothing of what was said, so the locked screen may show it.
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
            // Android 14 and later let it be swiped away: it comes back while Hex records.
            .setDeleteIntent(tap(null))
            .apply {
                if (!writing) addAction(Notification.Action.Builder(Icon.createWithResource(context, R.drawable.ic_check),
                    context.getString(R.string.recording_stop), tap(STOP)).build())
            }.build()
    }
}

/** Holds the microphone and the processor for a keyboard recording while the screen is locked or another app is open.
 * It starts nothing itself, and Android never starts it again after Hex was ended. */
internal class RecordingService : Service() {
    private var awake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == RecordingNotice.STOP) RecordingNotice.stopTapped()
        if (!RecordingNotice.raise(this)) stopSelf()
        else if (awake == null) awake = getSystemService(PowerManager::class.java)
            ?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "hex:recording")?.apply { setReferenceCounted(false); acquire() }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        RecordingNotice.lowered()
        awake?.release(); awake = null
        super.onDestroy()
    }
}
