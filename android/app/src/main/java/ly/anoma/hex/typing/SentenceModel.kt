package ly.anoma.hex.typing

import android.content.res.AssetManager
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

/** Only a replacement already proposed by the keyboard may change. */
internal data class SentenceChoice(val first: String, val original: String?, val replacement: String?) {
    companion object {
        fun choose(typed: String, fix: String?, scores: Map<String, Float>): SentenceChoice? {
            if (scores.size < 2 || scores.values.any { !it.isFinite() } || (fix != null && fix !in scores)) return null
            val ranked = scores.entries.sortedByDescending { it.value }
            val best = ranked.first().key
            val agreed = best == fix && best.indices.any { best.removeRange(it, it + 1) == typed }
            val confident = ranked[0].value - ranked[1].value >= 2f
            return SentenceChoice(best, fix, best.takeIf { fix != null && (agreed || confident) })
        }
    }
}

/** English WordPiece and the pinned two-layer BERT. No editor or sentence is retained. */
internal class SentenceModel private constructor(assets: AssetManager) {
    private val vocab = assets.open("context/vocab.txt").bufferedReader().useLines { lines ->
        lines.withIndex().associate { it.value to it.index }
    }
    private val weights = assets.openFd("context/bert.bin").use { fd ->
        FileInputStream(fd.fileDescriptor).channel.use {
            it.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length)
        }
    }

    init {
        check(vocab.size == 30522)
        System.loadLibrary("hexspeech")
    }

    private external fun logits(weights: ByteBuffer, tokens: IntArray, choices: IntArray): FloatArray?

    private fun tokens(before: String): IntArray {
        val ids = arrayListOf(vocab.getValue("[CLS]"))
        for (match in pieces.findAll(before.lowercase())) {
            val word = match.value
            var start = 0
            val mark = ids.size
            while (start < word.length) {
                var end = word.length
                while (end > start) {
                    val part = (if (start == 0) "" else "##") + word.substring(start, end)
                    val id = vocab[part]
                    if (id != null) { ids.add(id); break }
                    end--
                }
                if (end == start) {
                    ids.subList(mark, ids.size).clear()
                    ids.add(vocab.getValue("[UNK]"))
                    break
                }
                start = end
            }
        }
        ids.add(vocab.getValue("[MASK]"))
        ids.add(vocab.getValue("."))
        ids.add(vocab.getValue("[SEP]"))
        return ids.toIntArray()
    }

    fun scores(before: String, words: List<String>): Map<String, Float> {
        val known = words.distinct().filter { it in vocab }.take(8)
        if (known.size < 2 || before.isBlank()) return emptyMap()
        val values = logits(weights, tokens(before), known.map(vocab::getValue).toIntArray()) ?: return emptyMap()
        return known.zip(values.toList()).toMap()
    }

    companion object {
        private val pieces = Regex("""[a-z0-9]+|[^a-z0-9\s]""")
        @Volatile private var loaded: SentenceModel? = null

        // Called exclusively on workers. Even the first word never waits for model loading.
        fun open(assets: AssetManager): SentenceModel? = loaded ?: synchronized(this) {
            loaded ?: try {
                SentenceModel(assets).also { loaded = it }
            } catch (_: java.io.IOException) { null }
              catch (_: LinkageError) { null }
              catch (_: RuntimeException) { null }
        }

        fun sample(assets: AssetManager): Double? {
            val model = open(assets) ?: return null
            val examples = listOf(
                "The situation gave them renewed" to listOf("hope", "rope"),
                "We waited for the morning" to listOf("train", "rain"),
                "He shut the garden" to listOf("gate", "game"),
                "The cook poured in the" to listOf("milk", "silk")
            )
            fun pass() = examples.all { (prefix, words) -> model.scores(prefix, words).size == 2 }
            if (!pass()) return null
            val start = System.nanoTime()
            repeat(10) { if (!pass()) return null }
            return (System.nanoTime() - start) / 1e6 / (10 * examples.size)
        }
    }
}
