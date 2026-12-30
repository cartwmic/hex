package ly.anoma.hex.speech

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Properties

/** The samples of one dictation, written by the recorder and read a piece at a time by the transcriber. */
internal interface Recording {
    val count: Int
    fun append(pcm: ShortArray, n: Int)
    fun read(from: Int, to: Int): ShortArray
    fun close() {}
}

/** Kept in memory only: a private field's dictation, one for another app, or any with history off. */
internal class MemoryRecording(private val minute: Int = 16_000 * 60) : Recording {
    private val minutes = ArrayList<ShortArray>()
    override var count = 0
        private set
    @Synchronized override fun append(pcm: ShortArray, n: Int) {
        var from = 0
        while (from < n) {
            if (count == minutes.size * minute) minutes += ShortArray(minute)
            val at = count % minute
            val taken = minOf(n - from, minute - at)
            pcm.copyInto(minutes.last(), at, from, from + taken)
            from += taken; count += taken
        }
    }
    @Synchronized override fun read(from: Int, to: Int) = ShortArray(maxOf(0, minOf(to, count) - from)) { minutes[(from + it) / minute][(from + it) % minute] }
}

/** A WAV file written as the person speaks, so the words survive the process: every block is with Android once
 * [append] returns. The header's length is filled in by [close], or by [repair] when that never ran. */
internal class FileRecording(private val file: File) : Recording {
    private val out = FileOutputStream(file)
    private var bytes = ByteArray(0)
    @Volatile override var count = 0
        private set
    init { out.write(SpeechUpload.header(0)) }
    override fun append(pcm: ShortArray, n: Int) {
        if (bytes.size < n * 2) bytes = ByteArray(n * 2)
        for (i in 0 until n) { bytes[i * 2] = pcm[i].toByte(); bytes[i * 2 + 1] = (pcm[i].toInt() shr 8).toByte() }
        out.write(bytes, 0, n * 2)
        count += n
    }
    override fun read(from: Int, to: Int) = read(file, from, minOf(to, count))
    override fun close() {
        out.use { runCatching { it.fd.sync() } }
        repair(file)
    }

    companion object {
        const val HEADER = 44
        fun samples(file: File) = ((file.length() - HEADER) / 2).coerceIn(0, Int.MAX_VALUE.toLong()).toInt()
        fun read(file: File, from: Int, to: Int): ShortArray {
            val n = maxOf(0, to - from)
            val bytes = ByteArray(n * 2)
            RandomAccessFile(file, "r").use { it.seek(HEADER + from * 2L); it.readFully(bytes) }
            return ShortArray(n) { ((bytes[it * 2].toInt() and 0xff) or (bytes[it * 2 + 1].toInt() shl 8)).toShort() }
        }
        /** Makes the header say how much was really recorded. */
        fun repair(file: File) {
            if (!file.isFile || file.length() < HEADER) return
            val header = SpeechUpload.header(samples(file))
            RandomAccessFile(file, "rw").use { f ->
                val now = ByteArray(HEADER); f.readFully(now)
                if (!now.contentEquals(header)) { f.seek(0); f.write(header) }
            }
        }
    }
}

/** One dictation kept on the phone. [text] is what was written, empty until a transcription worked; [note] says why
 * the last one didn't; [model] is what wrote it, or was asked to. */
internal data class DictationEntry(val id: String, val at: Long, val samples: Int, val model: String, val text: String,
                                   val note: String, val bytes: Long) {
    val seconds get() = samples / 16_000
}

/** Every dictation's recording and words, in Hex's private storage and left out of backups, until the person deletes
 * them. A recording and its details are two files, so one torn write can't take the other with it. */
internal class DictationHistory(private val dir: File) {
    /** A dictation being recorded or transcribed in this process, with how far it is. */
    private val working = HashMap<String, String>()
    private val known = HashMap<String, DictationEntry>()
    /** Something changed; called on any thread. */
    @Volatile var changed: (() -> Unit)? = null

    private fun sound(id: String) = File(dir, "$id.wav")
    private fun details(id: String) = File(dir, "$id.txt")
    fun file(id: String) = sound(id)

    /** Starts keeping a dictation. */
    @Throws(IOException::class)
    @Synchronized fun begin(at: Long, model: String): Pair<String, Recording> {
        if (!dir.isDirectory && !dir.mkdirs()) throw IOException("no folder")
        var id = at
        while (sound(id.toString()).exists()) id++
        val name = id.toString()
        val recording = FileRecording(sound(name))
        try { write(DictationEntry(name, at, 0, model, "", "", 0)) } catch (e: IOException) { recording.close(); sound(name).delete(); throw e }
        working[name] = ""
        changed?.invoke()
        return name to recording
    }

    /** The transcription ended. A failed one ([text] null) keeps the words an earlier one wrote. */
    @Synchronized fun finish(id: String, text: String?, note: String?, model: String? = null) {
        working.remove(id)
        val old = entry(id)
        if (old != null) runCatching {
            write(old.copy(text = text ?: old.text, note = note.orEmpty(), model = if (text != null || old.text.isEmpty()) model ?: old.model else old.model))
        }
        changed?.invoke()
    }

    @Synchronized fun working(id: String, progress: String) { working[id] = progress; changed?.invoke() }
    /** Null when nothing is going on with [id]. */
    @Synchronized fun progress(id: String): String? = working[id]

    @Synchronized fun delete(id: String) {
        working.remove(id); known.remove(id)
        sound(id).delete(); details(id).delete()
        changed?.invoke()
    }
    /** Deletes everything but a dictation still going on. */
    @Synchronized fun clear() {
        ids().filterNot(working::containsKey).forEach { known.remove(it); sound(it).delete(); details(it).delete() }
        changed?.invoke()
    }

    private fun ids() = dir.list().orEmpty().filter { it.endsWith(".wav") }.map { it.removeSuffix(".wav") }
        .filter { it.toLongOrNull() != null }
    val size @Synchronized get() = ids().size
    /** Newest first. */
    @Synchronized fun entries(limit: Int = Int.MAX_VALUE): List<DictationEntry> =
        ids().sortedByDescending(String::toLong).take(limit).mapNotNull(::entry)
    @Synchronized fun entry(id: String): DictationEntry? {
        val file = sound(id)
        if (!file.isFile) return null
        val samples = FileRecording.samples(file)
        known[id]?.let { if (it.samples == samples) return it }
        // The process ended while it recorded: its header still says it is empty.
        if (id !in working) runCatching { FileRecording.repair(file) }
        val saved = Properties()
        runCatching { details(id).reader().use(saved::load) }
        fun value(name: String) = saved.getProperty(name).orEmpty()
        return DictationEntry(id, value("at").toLongOrNull() ?: id.toLong(), samples, value("model"), value("text"), value("note"),
            file.length()).also { if (id !in working) known[id] = it }
    }
    @Synchronized fun bytes() = dir.listFiles().orEmpty().sumOf(File::length)

    private fun write(entry: DictationEntry) {
        val part = File(dir, "${entry.id}.part")
        val saved = Properties()
        saved["at"] = entry.at.toString(); saved["model"] = entry.model; saved["text"] = entry.text; saved["note"] = entry.note
        part.writer().use { saved.store(it, null) }
        Files.move(part.toPath(), details(entry.id).toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        known.remove(entry.id)
    }

    companion object {
        @Volatile private var shared: DictationHistory? = null
        /** The one history of Hex's process, shared by the keyboard and the app. */
        fun of(context: Context): DictationHistory = shared ?: synchronized(this) {
            shared ?: DictationHistory(File(context.applicationContext.noBackupFilesDir, "dictations")).also { shared = it }
        }
    }
}

/** 65 s as 1:05, and from an hour on 1:01:05. */
internal fun clock(seconds: Int): String {
    val rest = "%02d".format(seconds % 60)
    return if (seconds < 3600) "${seconds / 60}:$rest" else "${seconds / 3600}:${"%02d".format(seconds / 60 % 60)}:$rest"
}
