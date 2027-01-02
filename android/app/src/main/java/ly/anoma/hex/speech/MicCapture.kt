package ly.anoma.hex.speech

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.flow.MutableStateFlow

internal enum class SpeechPhase { Idle, Opening, Listening, Transcribing }

private const val LOG_TAG = "HexSpeech"

/** Audio Whisper hears before the first voiced 40 ms block and after the last. A word's soft edges (an
 * initial "h" or "f", a final "s" or "t", a quiet speaker's last syllable) can sit under the voiced test's
 * −48 dBFS for a few hundred milliseconds. The 40 benchmark clips and 15 long ones kept the same text with
 * 0.3, 0.4 and 0.5 s after the speech; the longer end costs nothing measurable, so it gets 0.5 s. */
internal const val SPEECH_LEAD_MS = 300
internal const val SPEECH_TAIL_MS = 500

/** The part of a recording Whisper transcribes: from [SPEECH_LEAD_MS] before the speech ([first], -1 for none:
 * all of it) to [SPEECH_TAIL_MS] after it ([last], where it ends), within the [count] samples recorded ([SpeechEdges]).
 * Quiet around the speech only slows Whisper (3 s of speech in a 60 s recording took 8.5× as long) and
 * invites stray words ("you", a repeated sentence); pauses between words stay. */
internal fun speechSpan(first: Int, last: Int, count: Int, rate: Int = 16_000): IntRange =
    if (first < 0) 0 until count
    else maxOf(0, first - rate * SPEECH_LEAD_MS / 1000) until minOf(count, last + rate * SPEECH_TAIL_MS / 1000)

/** Voiced 40 ms blocks less than SPEECH_GAP_MS apart form a stretch, which is speech once it holds SPEECH_MIN_MS of
 * voice. A click, a knock or the tap on ✓ (one or two loud blocks) away from the speech never is, so it doesn't stretch
 * what Whisper hears; any word is longer. */
internal const val SPEECH_GAP_MS = 300
internal const val SPEECH_MIN_MS = 120

/** Where speech starts ([first], -1 for none yet) and ends ([last]) in a recording, fed its blocks in order. */
internal class SpeechEdges(private val rate: Int = 16_000) {
    var first = -1
        private set
    var last = 0
        private set
    private var start = -1
    private var end = 0
    private var voice = 0
    fun block(at: Int, n: Int, voiced: Boolean) {
        if (!voiced) return
        if (start < 0 || at - end > rate * SPEECH_GAP_MS / 1000) { start = at; voice = 0 }
        voice += n; end = at + n
        if (voice >= rate * SPEECH_MIN_MS / 1000) { if (first < 0) first = start; last = end }
    }
}

/** Labs › Dictation › Speech recognizer for apps: a recording nobody stops with ✓ ends by itself [quietMs] after
 * the speech ([SpeechEdges]) ends, or [waitMs] in when no speech came by then. */
internal class SpeechEnd(private val quietMs: Int, private val waitMs: Int, private val rate: Int = 16_000) {
    /** Whether a recording [count] samples long, its speech where [edges] puts it, has ended. */
    fun reached(edges: SpeechEdges, count: Int) =
        if (edges.first < 0) count >= rate.toLong() * waitMs / 1000
        else count - edges.last >= rate.toLong() * quietMs / 1000
}

/** A microphone's own noise never reads exactly 0, so this long a run of nothing but zero samples, before any other,
 * means the phone muted the capture (Samsung's Modes and Routines when Hex isn't allowed, Android's microphone access
 * switch): the recorder starts and reports recording, but every buffer is silence. */
internal const val SILENCED_MS = 1000

/** Said instead of "No speech heard" when [Silenced] ends a dictation. */
internal const val MIC_MUTED_NOTE = "The phone muted the microphone"

/** Whether a recording has so far read only exact zeros for [SILENCED_MS], fed its samples in order (leaving out the
 * head Labs › Dictation sounds zeroes itself). Once one sample isn't 0 it never is. */
internal class Silenced(private val rate: Int = 16_000) {
    private var zeros = 0
    private var live = false
    fun block(pcm: ShortArray, from: Int, to: Int): Boolean {
        if (live) return false
        for (i in from until to) if (pcm[i].toInt() != 0) { live = true; return false }
        zeros += to - from
        return zeros >= rate * SILENCED_MS / 1000
    }
}

private fun ShortArray.any(from: Int, to: Int): Boolean {
    for (i in from until to) if (this[i].toInt() != 0) return true
    return false
}

internal const val FAILED_NOTE = "Couldn’t transcribe. Try again."
/** In the history, for a dictation the person discarded: its words can still be had. */
internal const val DISCARDED_NOTE = "Discarded"
internal const val PART_NOTE = "Part of this couldn’t be transcribed"
internal const val STORAGE_NOTE = "Stopped: the phone’s storage is full"
internal const val SERVER_NAME = "My server"
internal const val FASTER_NAME = "Faster English"
internal const val PARAKEET_V3_NAME = "Parakeet v3"
/** A microphone left on without Android's notice: this long without speech ends a dictation as ✓ does. */
private const val IDLE_MS = 300_000
private const val RECOGNIZER_MS = 60_000

/** Names a dictation's decode to whisper.cpp, in this process (Home and the keyboard share the model). */
private val jobs = AtomicLong()

/** Where a dictation was made, for Labs › Diagnostics' last dictation. */
internal enum class DictationPlace { Keyboard, Home, QuickSettings, SpeechRequest, Recognizer }

/** The speech model when ✓ was tapped: loaded before the dictation, loaded while the person spoke, still loading
 * (ready [DictationTimes.modelReadyMs] after ✓), loaded by the decode itself after ✓, or not known. */
internal enum class ModelAtTick { Loaded, LoadedWhileSpeaking, Loading, LoadedAfter, Unknown }

/** [ModelAtTick] from the times (System.nanoTime) of ✓ ([tick]) and of the model's load ahead of the dictation
 * ([prepared], 0 when it never finished), whether that load read the model ([prepareLoaded]), and whether the
 * decode had to load it ([decodeLoaded]). */
internal fun modelAtTick(tick: Long, prepared: Long, prepareLoaded: Boolean, decodeLoaded: Boolean) = when {
    decodeLoaded -> ModelAtTick.LoadedAfter
    prepared == 0L -> ModelAtTick.Unknown
    prepareLoaded && tick != 0L && prepared > tick -> ModelAtTick.Loading
    prepareLoaded -> ModelAtTick.LoadedWhileSpeaking
    else -> ModelAtTick.Loaded
}

/** The last dictation that reached a speech model, for Labs › Diagnostics: durations only, never what was said or typed.
 * Times are ms after ✓ (after recording stopped when it stopped by itself, [tick] false); [insertedMs] is null
 * when no text went in. [timings] are whisper.cpp's (Whisper.timings; null when today's model didn't run, since the
 * faster model gives no split), [cpuMs] the process's processor time during the decode (-1: unreadable), [ran] the
 * model that wrote the text, [threads] the threads it ran on (0: not known) and [choice] the language Labs › Automatic
 * listens for the language chose (null with the lab off). */
internal class DictationTimes(val place: DictationPlace, val recordedMs: Long, val keptMs: Long, val model: ModelAtTick,
                              val modelReadyMs: Long, val tick: Boolean, val stoppedMs: Long, val decodeStartedMs: Long,
                              val decodeEndedMs: Long, val insertedMs: Long?, val cpuMs: Long, val timings: LongArray?,
                              val ran: RanOn = RanOn.Standard, val threads: Int = 0, val choice: LanguageChoice? = null)

/** Held in memory only, so it goes when Hex's process ends; Home and the keyboard share the process. */
internal val lastDictation = MutableStateFlow<DictationTimes?>(null)

// The IME calls start/finish/cancel on the main thread. One worker records, another transcribes,
// so a dictation can start while the one before is still transcribing (as desktop Hex queues
// them); results are inserted in the order they were spoken. Every posted result belongs to its
// original ticket, including failures.
internal class MicCapture(
    /** Reads Labs › Dictation sounds at each start. */
    private val context: Context,
    private val recognizer: Recognizer,
    private val place: DictationPlace,
    private val update: (SpeechPhase, String?) -> Unit,
    private val meter: (Float) -> Unit,
    /** The text, what was heard, the options it was written with and the field number [start] was given. */
    private val insert: (String, String, SpeechOptions, Int) -> Unit,
    /** Speech began in a recording started with a [SpeechEnd] (Labs › Dictation › Speech recognizer for apps). */
    private val speaking: () -> Unit = {},
    /** A history-off recording that heard no speech or failed: held in memory only so the person can retry or discard it. */
    private val keepRetry: (Recording, SpeechOptions, Int) -> Unit = { _, _, _ -> },
    /** Decides whether a recording piece holds speech; defaults to on-device Silero VAD. */
    private val hasSpeech: (ShortArray) -> Boolean = { SpeechDetector.hasSpeech(context, it) },
) {
    /** One piece of a dictation, cut at a pause ([SpeechPieces]), and what the model heard in it. */
    private class Piece(val from: Int, val to: Int) {
        var heard: String? = null
        var done = false
    }
    private class Ticket(val options: SpeechOptions, @Volatile var field: Int, val end: SpeechEnd?, val audio: Context?, val keep: Boolean,
                         /** It began as the keyboard opened, with no tap on it so far: it has no notice and ends when the keyboard goes away. */
                         @Volatile var byItself: Boolean = false) {
        /** Where the samples go: the history's file, or memory for a dictation that isn't kept. */
        @Volatile var recording: Recording? = null
        /** The history's entry until the dictation's outcome is written to it ([settle]). */
        var entry: String? = null
        @Volatile var voiced = 0
        /** Touched only by the transcription thread. */
        val pieces = ArrayList<Piece>()
        var spoken: DictationLanguage? = null
        var problem: String? = null
        var lowMemory: String? = null
        val job = jobs.incrementAndGet()
        @Volatile var finish = false
        @Volatile var cancelled = false
        /** The keyboard's field went away: its notes aren't shown in the next one. */
        var left = false
        var done = false
        var note: String? = null
        var text: String? = null
        /** What the model heard, before formatting: Labs › Learn from my fixes follows the raw words. */
        var heard: String? = null
        /** [options] in the language Labs › Automatic listens for the language chose for it, once decoded. */
        var written: SpeechOptions? = null
        // Labs › Diagnostics' last dictation: System.nanoTime of each step (0: not reached) and sample counts.
        @Volatile var tickAt = 0L
        var preparedAt = 0L
        var prepareLoaded = false
        var stoppedAt = 0L
        var recorded = 0
        var kept = 0
        var spent: SpeechModel.Spent? = null
        // Labs › Dictation sounds, as it was when the dictation started: whether it plays them, the start sound's length
        // plus START_GUARD_EXTRA_MS, whether the start sound is still to play or be dropped, when the zeroed head of the
        // recording ends (uptime ms: when the start sound played plus that guard; 0: nothing to zero), whether the start
        // sound played, when the stop sound played (uptime ms, 0: not) and whether the dictation failed (the error sound).
        var sounds = false
        var guardMs = 0L
        @Volatile var startPending = false
        @Volatile var muteEndsAt = 0L
        @Volatile var startSounded = false
        var stopSoundAt = 0L
        var failed = false
    }
    private val main = Handler(Looper.getMainLooper())
    private val recorder = Executors.newSingleThreadExecutor { Thread(it, "Hex dictation") }
    private val transcriber = Executors.newSingleThreadExecutor { Thread(it, "Hex transcription") }
    /** The dictation holding the microphone. */
    private var active: Ticket? = null
    /** Dictations that stopped recording, oldest first, until their text is inserted. */
    private val queue = ArrayDeque<Ticket>()
    /** The dictation Whisper is decoding, so discarding it stops the decode. */
    @Volatile private var decoding: Ticket? = null
    var phase = SpeechPhase.Idle
        private set
    /** Whether a new dictation can start: nothing holds the microphone. */
    val canStart get() = active == null
    val usingServer get() = (active ?: queue.firstOrNull())?.options?.server != null
    private val serverSpeech = ServerSpeech(context)
    private val history = DictationHistory.of(context)
    /** How long the dictation holding the microphone has recorded. */
    val seconds get() = (active?.recording?.count ?: 0) / 16_000

    /** [field]: the keyboard's number for the field it is spoken in, handed back with the text. [end]: the recording
     * also stops by itself once the speech ends (null: only ✓ or [IDLE_MS] without speech end it). [audio]: the context the
     * microphone is opened with, so Android counts it for the app that asked (null: Hex's own). [keep]: whether the
     * recording and its words may go into the history, false for a field that asks not to be remembered. [byItself]: it
     * begins because the keyboard opened, not by a tap. */
    fun start(options: SpeechOptions, field: Int = 0, end: SpeechEnd? = null, audio: Context? = null, keep: Boolean = true,
              byItself: Boolean = false) {
        if (active != null) return
        val ticket = Ticket(options, field, end, audio, keep && SpeechPreferences(context).history, byItself)
        DictationSounds.prepare(context)?.let { ticket.sounds = true; ticket.guardMs = it; ticket.startPending = true }
        active = ticket
        publish(SpeechPhase.Opening)
        // The model loads while the person speaks, not after they let go.
        transcriber.execute {
            try {
                if (!ticket.cancelled && ticket.options.server == null) { ticket.prepareLoaded = recognizer.prepare(ticket.options); ticket.preparedAt = System.nanoTime() }
            } catch (_: Throwable) {}
        }
        recorder.execute {
            try {
                record(ticket)
            } catch (_: SecurityException) {
                failed(ticket, "Allow the microphone in Hex")
            } catch (_: Exception) {
                failed(ticket, "Microphone unavailable. Try again.")
            }
        }
    }

    /** The recording goes on when the keyboard goes away ([recordingGoesOn]). */
    val goesOn get() = active?.let { recordingGoesOn(place, RecordingNotice.shown, it.byItself) } == true
    /** The recording began as the keyboard opened and wasn't tapped since. */
    val byItself get() = active?.byItself == true
    /** A tap on the bar takes over a recording that began [byItself]: from now on it has its notice and goes on. */
    fun takeOver() {
        val ticket = active?.takeIf { it.byItself && !it.finish } ?: return
        ticket.byItself = false
        publish(phase)
    }

    /** ✓, a hold's release, the notice's Stop, or the keyboard hiding with its field still there: the microphone stops
     * now and what was heard is transcribed. [field]: the field ✓ was tapped in, which may be another one than the
     * recording began in when it went on through a locked screen or another app; the text goes in there. */
    fun finish(field: Int? = null) {
        val ticket = active ?: return
        if (field != null && !ticket.finish) { ticket.field = field; ticket.left = false }
        if (ticket.tickAt == 0L) ticket.tickAt = System.nanoTime()
        ticket.finish = true
        publish(SpeechPhase.Transcribing)
    }

    /** The ✕: discards the dictation recording now, else the ones still transcribing. Earlier
     * dictations still arrive when a later one is discarded while it records. */
    fun cancelLatest() {
        val ticket = active
        if (ticket != null) {
            // Like the stop sound, only once the start sound has played.
            if (ticket.sounds && ticket.startSounded) DictationSounds.play(SoundCue.Cancel)
            ticket.cancelled = true
            active = null
            settle(ticket, null, DISCARDED_NOTE)
            abortDecoding()
            publish(current())
        } else cancel(sound = true)
    }

    /** The keyboard's field went away: a recording that can't go on ([goesOn]) stops as with ✓ and is still transcribed,
     * and nothing of it is shown in the next field; [insert] gets each text with its old field number, so the keyboard keeps it rather than type it. */
    fun leave() {
        queue.forEach { it.left = true }
        active?.let { it.left = true; if (!goesOn) finish() }
    }

    private var retiring = false
    /** The keyboard's service ends (another keyboard was chosen): what was said is still transcribed, into the history. */
    fun retire() {
        if (phase == SpeechPhase.Idle) { close(); return }
        retiring = true
        active?.left = true
        finish()
    }

    /** Nothing recording or transcribing goes in: Next keyboard, Home or the Quick Settings sheet closing. A decode in progress stops too, or the next dictation's load and decode would wait for it. */
    fun cancel(sound: Boolean = false) {
        // Labs › Dictation sounds: the cancel sound only when the person discards a dictation (✕, Cancel, Home's pages)
        // and something was discarded; Hex closing, the screen going off or a field going away discard silently.
        // A recording counts once its start sound played, like the stop sound; a transcribing one already sounded both.
        val discarded = active?.takeIf { it.startSounded } ?: queue.firstOrNull()
        if (sound && discarded?.sounds == true) DictationSounds.play(SoundCue.Cancel)
        active?.cancelled = true
        active?.let { settle(it, null, DISCARDED_NOTE) }
        active = null
        queue.forEach { it.cancelled = true; settle(it, null, DISCARDED_NOTE) }
        queue.clear()
        abortDecoding()
        publish(SpeechPhase.Idle)
    }

    private fun abortDecoding() {
        decoding?.takeIf { it.cancelled }?.let {
            if (it.options.server != null) serverSpeech.abort(it.job) else recognizer.abort(it.job)
        }
    }

    fun close() { cancel(); retries.keys.toList().forEach(::stopRetry); recorder.shutdownNow(); transcriber.shutdownNow() }

    /** [ticket]'s outcome goes into its history entry, once. Discarded brief recordings leave no entry;
     * "No speech heard" and failed recordings stay in the history so the person can retry them. */
    private fun settle(ticket: Ticket, text: String?, note: String?, model: String? = null) {
        val id = synchronized(ticket) { ticket.entry.also { ticket.entry = null } } ?: return
        val recorded = ticket.recording?.count ?: 0
        val discardShort = note == DISCARDED_NOTE && (recorded == 0 || ticket.voiced < 1_600 && recorded < 32_000)
        if (text == null && (recorded < 4_000 || discardShort)) history.delete(id)
        else history.finish(id, text, note, model)
    }

    /** Retries from the history, by entry. */
    private val retries = java.util.concurrent.ConcurrentHashMap<String, Ticket>()

    /** Transcribes the history's recording [id] again with [options]; its text goes into the history, never into a
     * field. Each piece waits its turn behind dictations, so a long retry never holds one up for longer than a piece. */
    fun retry(id: String, options: SpeechOptions) {
        if (history.progress(id) != null || history.entry(id) == null) return
        val ticket = Ticket(options, 0, null, null, false)
        retries[id] = ticket
        history.working(id, "")
        fun next(piece: Int) {
            if (transcriber.isShutdown) return
            transcriber.execute {
                decoding = ticket
                try {
                    if (ticket.cancelled) return@execute
                    if (piece == 0) {
                        val file = history.file(id)
                        val count = FileRecording.samples(file)
                        ticket.recording = object : Recording {
                            override val count = count
                            override fun append(pcm: ShortArray, n: Int) = Unit
                            override fun read(from: Int, to: Int) = FileRecording.read(file, from, minOf(to, count))
                        }
                        SpeechPieces.all(count, limits(options)) { from, to -> FileRecording.read(file, from, to) }
                            .mapTo(ticket.pieces) { Piece(it.first, it.last + 1) }
                    }
                    if (piece < ticket.pieces.size) {
                        if (ticket.pieces.size > 1) history.working(id, "${piece + 1}/${ticket.pieces.size}")
                        decode(ticket, ticket.pieces[piece], skipVad = true)
                        if (!ticket.cancelled && ticket.pieces[piece].done) { next(piece + 1); return@execute }
                    }
                    if (ticket.cancelled) return@execute
                    val raw = SpeechPieces.join(ticket.pieces.mapNotNull { it.heard }, ticket.spoken ?: options.spoken)
                    val text = if (ticket.pieces.all { it.done }) SpokenText.format(raw, ticket.spoken?.let(options::writtenIn) ?: options) else null
                    retried(ticket, id, text?.takeIf(String::isNotEmpty), when (text) {
                        null -> ticket.problem ?: FAILED_NOTE
                        "" -> "No speech heard"
                        else -> null
                    })
                } catch (_: Throwable) {
                    retried(ticket, id, null, FAILED_NOTE)
                } finally {
                    decoding = null
                }
            }
        }
        next(0)
    }

    private fun retried(ticket: Ticket, id: String, text: String?, note: String?) {
        if (retries.remove(id, ticket)) history.finish(id, text, note, modelName(ticket))
    }

    fun retrying(id: String) = retries.containsKey(id)

    fun stopRetry(id: String) {
        val ticket = retries[id] ?: return
        ticket.cancelled = true
        abortDecoding()
        retried(ticket, id, null, "Stopped")
    }

    /** Retries a history-off in-memory recording once, bypassing the speech detector so the person can force-transcribe
     * a quiet clip. Never writes to disk. */
    fun retryMemory(recording: Recording, options: SpeechOptions, field: Int) {
        val ticket = Ticket(options, field, null, null, keep = false)
        ticket.recording = recording
        ticket.recorded = recording.count
        SpeechPieces.all(recording.count, limits(options)) { from, to -> recording.read(from, to) }
            .mapTo(ticket.pieces) { Piece(it.first, it.last + 1) }
        transcribe(ticket, note = null, skipVad = true)
    }

    private fun limits(options: SpeechOptions) = if (options.server != null) PieceLimits.Server else PieceLimits.Phone

    /** What wrote [ticket], as the history names it; before a decode, what it is about to ask. */
    private fun modelName(ticket: Ticket): String {
        val options = ticket.options
        return when {
            options.server != null -> SERVER_NAME
            options.parakeetV3 -> PARAKEET_V3_NAME
            (ticket.spent?.ran ?: if (engineFor(options) == Engine.English) RanOn.Faster else RanOn.Standard) == RanOn.Faster -> FASTER_NAME
            else -> ModelStore.localModels[options.model ?: if (options.translate) ModelStore.small else SpeechPreferences(context).localModel] ?: "Small"
        }
    }

    private fun current() = when {
        active != null -> phase.takeIf { it == SpeechPhase.Opening || it == SpeechPhase.Listening } ?: SpeechPhase.Listening
        queue.isNotEmpty() -> SpeechPhase.Transcribing
        else -> SpeechPhase.Idle
    }

    private fun publish(value: SpeechPhase, note: String? = null) {
        phase = value
        if (place == DictationPlace.Keyboard) when (value) {
            SpeechPhase.Idle -> RecordingNotice.end(context, this)
            SpeechPhase.Transcribing -> RecordingNotice.show(context, this, NoticeState.Writing) {}
            else -> if (!byItself) RecordingNotice.show(context, this, NoticeState.Recording) { finish() }
        }
        update(value, note)
        if (retiring && value == SpeechPhase.Idle) { retiring = false; close() }
    }

    /** A dictation ends: recording stopped with nothing to transcribe, or its text is ready. */
    private fun complete(ticket: Ticket, note: String? = null, text: String? = null, heard: String? = null,
                         written: SpeechOptions? = null, failed: Boolean = false) = main.post {
        if (active === ticket) active = null
        if (ticket.cancelled) { publish(current()); return@post }
        ticket.done = true; ticket.note = note; ticket.text = text; ticket.heard = heard; ticket.written = written
        ticket.failed = failed
        if (ticket !in queue) queue.addLast(ticket)
        var shown: String? = null
        while (queue.firstOrNull()?.done == true) {
            val next = queue.removeFirst()
            if (!next.left) shown = next.note ?: shown
            next.text?.let { insert(it, next.heard ?: it, next.written ?: next.options, next.field) }
            sound(next)
            next.spent?.let {
                val times = durations(next, it, if (next.text != null) System.nanoTime() else 0L)
                lastDictation.value = times
                // Labs › Pick the English model for this phone: numbers only, and never at a dictation's cost.
                try { recognizer.timed(times, next.options) } catch (_: Exception) {}
            }
        }
        publish(current(), shown)
    }

    /** Labs › Dictation sounds once [ticket]'s outcome is shown: the error sound for a failure, and done for text that
     * went in [DONE_AFTER_STOP_MS] or more after the stop sound. Neither plays while another dictation records, which
     * would hear it. */
    private fun sound(ticket: Ticket) {
        if (!ticket.sounds || active != null) return
        when {
            ticket.failed -> DictationSounds.play(SoundCue.Error)
            ticket.text != null && ticket.stopSoundAt != 0L &&
                SystemClock.uptimeMillis() - ticket.stopSoundAt >= DONE_AFTER_STOP_MS -> DictationSounds.play(SoundCue.Done)
        }
    }

    /** The start sound played at [at] (uptime ms), or never (null): the recorder zeroes up to its end and the guard, and
     * stops zeroing everything it reads. */
    private fun startPlayed(ticket: Ticket, at: Long?) {
        if (at != null) { ticket.muteEndsAt = at + ticket.guardMs; ticket.startSounded = true }
        ticket.startPending = false
    }

    /** [ticket]'s durations once its text went in at [inserted] (0: no text). Arithmetic only. */
    private fun durations(ticket: Ticket, spent: SpeechModel.Spent, inserted: Long): DictationTimes {
        val base = if (ticket.tickAt != 0L) ticket.tickAt else ticket.stoppedAt
        fun ms(at: Long) = (at - base) / 1_000_000
        return DictationTimes(place, ticket.recorded * 1000L / 16_000, ticket.kept * 1000L / 16_000,
            modelAtTick(ticket.tickAt, ticket.preparedAt, ticket.prepareLoaded, spent.loaded),
            if (ticket.preparedAt != 0L) ms(ticket.preparedAt) else 0,
            ticket.tickAt != 0L, ms(ticket.stoppedAt), ms(spent.startedAt), ms(spent.endedAt),
            if (inserted != 0L) ms(inserted) else null, spent.cpuMs, spent.timings, spent.ran, spent.threads, spent.choice)
    }

    /** Transcribes one piece of [ticket] on the transcription thread. Once Silero VAD finds speech, the whole uncut
     * piece is sent to the model; explicit retries ([skipVad]) bypass VAD. */
    private fun decode(ticket: Ticket, piece: Piece, skipVad: Boolean = false) {
        val raw = ticket.recording?.read(piece.from, piece.to) ?: return
        if (!skipVad && !hasSpeech(raw)) { piece.done = true; return }
        val pcm = SpeechPieces.prepare(raw)
        val server = ticket.options.server
        val heard = if (server == null) {
            recognizer.decode(pcm, pcm.size, ticket.options, ticket.job).also { ticket.spent = recognizer.spent(ticket.job) }
        } else serverSpeech.decode(server, pcm, pcm.size, ticket.job) { ticket.cancelled }
        if (heard.text == null) { ticket.problem = heard.note; return }
        ticket.kept += pcm.size
        ticket.lowMemory = heard.note ?: ticket.lowMemory
        // Labs › Automatic listens for the language: formatted and inserted in the language it was written in.
        ticket.spoken = ticket.spoken ?: heard.spoken
        piece.heard = heard.text
        piece.done = true
    }

    /** The recording from [from] to [to] is settled: it is transcribed while the person goes on speaking. */
    private fun piece(ticket: Ticket, from: Int, to: Int) = transcriber.execute {
        // Set before the check: cancel() either sees it and stops the decode, or this sees the ticket cancelled.
        decoding = ticket
        val piece = Piece(from, to)
        ticket.pieces += piece
        try {
            if (!ticket.cancelled) decode(ticket, piece)
        } catch (_: UnsatisfiedLinkError) {
            ticket.problem = "Speech model unavailable"
        } catch (_: Exception) {
        } finally {
            decoding = null
        }
    }

    /** Recording stopped with audio to transcribe: queue it behind earlier dictations. [note] goes with its text. */
    private fun transcribe(ticket: Ticket, note: String?, skipVad: Boolean = false) = main.post {
        if (active === ticket) active = null
        if (ticket.cancelled) { publish(current()); return@post }
        queue.addLast(ticket)
        publish(current())
        transcriber.execute {
            decoding = ticket
            try {
                if (ticket.cancelled) return@execute
                var missing: String? = null
                // A piece that failed (the server out of reach for a moment) gets one more try before the dictation does.
                for (piece in ticket.pieces) {
                    if (piece.done) continue
                    decode(ticket, piece, skipVad)
                    if (ticket.cancelled) return@execute
                    if (piece.done) continue
                    // With a recording kept, all of it can be retried. Without one, the pieces that worked are all there is.
                    if (ticket.entry != null || ticket.pieces.none { !it.heard.isNullOrBlank() }) {
                        failed(ticket, ticket.problem ?: FAILED_NOTE); return@execute
                    }
                    missing = PART_NOTE
                }
                val options = ticket.spoken?.let(ticket.options::writtenIn) ?: ticket.options
                val raw = SpeechPieces.join(ticket.pieces.mapNotNull { it.heard }, options.spoken)
                val text = SpokenText.format(raw, options)
                val model = modelName(ticket)
                // Durations describe one decode after ✓, which a dictation in several pieces isn't.
                if (ticket.pieces.size > 1) ticket.spent = null
                if (text.isEmpty()) {
                    val inMemory = ticket.entry == null
                    settle(ticket, null, "No speech heard", model)
                    if (inMemory && !skipVad && !ticket.cancelled) {
                        ticket.recording?.takeIf { it.count >= 4_000 }?.let { rec ->
                            main.post { keepRetry(rec, ticket.options, ticket.field) }
                        }
                    }
                    complete(ticket, "No speech heard")
                } else {
                    settle(ticket, text, null, model)
                    complete(ticket, dictationNote(missing ?: note, ticket.lowMemory), text, raw, options)
                }
            } catch (_: UnsatisfiedLinkError) {
                failed(ticket, "Speech model unavailable")
            } catch (_: Exception) {
                failed(ticket, FAILED_NOTE)
            } finally {
                decoding = null
            }
        }
    }

    private fun failed(ticket: Ticket, note: String) {
        val inMemory = ticket.entry == null
        settle(ticket, null, note)
        if (inMemory && note != MIC_MUTED_NOTE && !ticket.cancelled) {
            ticket.recording?.takeIf { it.count >= 4_000 }?.let { rec ->
                main.post { keepRetry(rec, ticket.options, ticket.field) }
            }
        }
        complete(ticket, note, failed = true)
    }

    /** Opens the ticket's recording: in the history, or in memory when it isn't kept or the phone can't write it. */
    private fun open(ticket: Ticket): Recording {
        if (ticket.keep) try {
            val (id, recording) = history.begin(System.currentTimeMillis(), modelName(ticket))
            synchronized(ticket) { ticket.entry = id }
            return recording.also { ticket.recording = it }
        } catch (_: java.io.IOException) {}
        return MemoryRecording().also { ticket.recording = it }
    }

    // Transient exclusive audio focus pauses/ducks media while listening, VOICE_RECOGNITION selects Android's
    // speech input path, and API 31 setCommunicationDevice routes connected Bluetooth HFP/BLE headsets.
    // The samples go to the ticket's recording as they arrive, before any of them is transcribed, so a crash, a hang
    // or a failure loses nothing that was said.
    @SuppressLint("MissingPermission")
    private fun record(ticket: Ticket) {
        if (ticket.cancelled) return
        val rate = 16_000
        val block = rate / 25
        val minBuffer = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        check(minBuffer > 0)
        val pcm = ShortArray(block)
        val audioManager = context.getSystemService(AudioManager::class.java)
        val focusRequest = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE)
            .setAudioAttributes(AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANT)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build())
            .setOnAudioFocusChangeListener {}
            .build()
        var hasFocus = false
        var routedBt = false
        val record = AudioRecord.Builder()
            .apply { ticket.audio?.let { setContext(it) } }
            .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
            .setAudioFormat(AudioFormat.Builder().setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
            // Two seconds, so the reader can fall behind while an earlier dictation transcribes.
            .setBufferSizeInBytes(maxOf(minBuffer, rate * 2 * 2)).build()
        var count = 0
        var voiced = 0
        var lastVoiced = 0
        var note: String? = null
        val pieces = SpeechPieces(limits(ticket.options), rate)
        var recording: Recording? = null
        val edges = SpeechEdges(rate)
        var lastUpdate = 0L
        var lastNoticeCheck = 0L
        var recordingStarted = 0L
        val silence = Silenced(rate)
        var silenced = false
        var spoke = false
        var zeros = 0
        var muted = false
        try {
            check(record.state == AudioRecord.STATE_INITIALIZED)
            if (!ticket.cancelled && !ticket.finish) {
                hasFocus = runCatching {
                    audioManager?.requestAudioFocus(focusRequest) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
                }.getOrDefault(false)
                val btComm = runCatching {
                    audioManager?.availableCommunicationDevices?.firstOrNull {
                        it.type == AudioDeviceInfo.TYPE_BLE_HEADSET || it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
                    }
                }.getOrNull()
                if (btComm != null) {
                    routedBt = runCatching { audioManager?.setCommunicationDevice(btComm) == true }.getOrDefault(false)
                    runCatching {
                        audioManager?.getDevices(AudioManager.GET_DEVICES_INPUTS)?.firstOrNull {
                            it.type == AudioDeviceInfo.TYPE_BLE_HEADSET || it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
                        }?.let(record::setPreferredDevice)
                    }
                }
                record.startRecording()
                recordingStarted = SystemClock.uptimeMillis()
                check(record.recordingState == AudioRecord.RECORDSTATE_RECORDING)
                main.post {
                    if (active === ticket && !ticket.finish) {
                        publish(SpeechPhase.Listening)
                        // Labs › Dictation sounds: the microphone is open. What it hears of this is zeroed below.
                        // A start sound still waiting for its set is dropped once the dictation stopped or was discarded,
                        // so it never plays after the microphone closed.
                        if (ticket.sounds) DictationSounds.play(SoundCue.Start,
                            wanted = { active === ticket && !ticket.finish && !ticket.cancelled }) { at -> startPlayed(ticket, at) }
                    } else ticket.startPending = false
                }
            }
            var emptyReads = 0
            // Nobody ends a recording made for another app, so noise that never goes quiet can't keep one open.
            val most = if (ticket.end != null) rate * RECOGNIZER_MS / 1000 else Int.MAX_VALUE - block
            if (!ticket.finish && !ticket.cancelled) recording = open(ticket)
            while (!ticket.finish && !ticket.cancelled && !silenced && count < most) {
                val n = record.read(pcm, 0, block, AudioRecord.READ_BLOCKING)
                if (n == 0) {
                    if (++emptyReads <= 10) continue
                    if (count > 0) break
                    error("AudioRecord returned 0")
                }
                if (n < 0) {
                    if (count > 0) break
                    error("AudioRecord read error: $n")
                }
                emptyReads = 0
                // The start sound and START_GUARD_EXTRA_MS after it are silence to Whisper (0 with the lab off).
                val head = startMuteSamples(ticket.startPending, ticket.muteEndsAt, recordingStarted, rate)
                if (count < head) pcm.fill(0, 0, minOf(n, head - count))
                val heardFrom = maxOf(0, head - count)
                if (heardFrom < n && silence.block(pcm, heardFrom, n)) silenced = true
                // Later silencing (a call, Android's microphone switch) passes, so it is said in the notice, not an end.
                zeros = if (pcm.any(0, n)) 0 else minOf(zeros + n, rate)
                if (muted != (zeros >= rate)) {
                    muted = !muted
                    val now = muted
                    if (place == DictationPlace.Keyboard) main.post { if (active === ticket && !ticket.finish && !ticket.byItself) RecordingNotice.muted(context, this, now) }
                }
                val rms = rms(pcm, 0, n)
                try { recording!!.append(pcm, n) } catch (_: java.io.IOException) { note = STORAGE_NOTE; break }
                catch (_: OutOfMemoryError) { note = STORAGE_NOTE; break }
                if (rms > VOICED_RMS) { voiced += n; ticket.voiced = voiced; lastVoiced = count + n }
                edges.block(count, n, rms > VOICED_RMS)
                val from = pieces.start
                val cut = pieces.block(count, n, rms)
                count += n
                if (cut != null) piece(ticket, from, cut)
                // With the notice up only the person ends it: a long think is no end.
                if (count - lastVoiced >= rate * (IDLE_MS / 1000) && !recordingGoesOn(place, RecordingNotice.shown, ticket.byItself)) break
                val end = ticket.end
                if (end != null) {
                    if (!spoke && edges.first >= 0) {
                        spoke = true
                        main.post { if (active === ticket && !ticket.cancelled) speaking() }
                    }
                    // The speech ended: stopped as with ✓, which Diagnostics' last dictation counts it as.
                    if (end.reached(edges, count)) { if (ticket.tickAt == 0L) ticket.tickAt = System.nanoTime(); break }
                }
                val now = SystemClock.elapsedRealtime()
                if (now - lastNoticeCheck >= 1_000) {
                    lastNoticeCheck = now
                    if (place == DictationPlace.Keyboard && !ticket.byItself &&
                        noticeBlocked(RecordingNotice.shown, RecordingNotice.allowed(context))) {
                        main.post { if (active === ticket && !ticket.finish && !ticket.byItself) RecordingNotice.checkAllowed(context, this) }
                    }
                }
                if (now - lastUpdate >= 75) {
                    lastUpdate = now
                    main.post { if (active === ticket && phase == SpeechPhase.Listening) meter(rms.toFloat()) }
                }
            }
        } finally {
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) record.stop()
            } finally {
                try { record.release() } finally {
                    if (routedBt) runCatching { audioManager?.clearCommunicationDevice() }
                    if (hasFocus) runCatching { audioManager?.abandonAudioFocusRequest(focusRequest) }
                    // After the microphone is closed: writing out a long recording can take a moment.
                    runCatching { recording?.close() }
                    // Discarded before its entry existed.
                    if (ticket.cancelled) settle(ticket, null, DISCARDED_NOTE)
                }
            }
        }
        ticket.stoppedAt = System.nanoTime()
        // Labs › Dictation sounds: the stop sound once the microphone is closed, so the recording never holds it; a
        // dictation whose start sound never played (stopped before the microphone opened) stays silent.
        if (ticket.sounds && !ticket.cancelled) main.post {
            if (ticket.startSounded && !ticket.cancelled) { ticket.stopSoundAt = SystemClock.uptimeMillis(); DictationSounds.play(SoundCue.Stop) }
        }
        ticket.recorded = count
        // Only with "setprop log.tag.HexSpeech DEBUG": how much audio arrived, never the audio or its words.
        if (Log.isLoggable(LOG_TAG, Log.DEBUG)) Log.d(LOG_TAG, "captured $count samples, $voiced voiced")
        if (ticket.cancelled) return
        // A muted capture stops at once with its own note, rather than listening on and reading as a quiet room.
        if (silenced) {
            failed(ticket, MIC_MUTED_NOTE)
            return
        }
        if (count < rate / 4) {
            settle(ticket, null, "No speech heard")
            complete(ticket, "No speech heard")
            return
        }
        if (pieces.start < count) piece(ticket, pieces.start, count)
        transcribe(ticket, note)
    }
}
