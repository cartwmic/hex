package ly.anoma.hex.keyboard

import java.text.Normalizer
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min
import ly.anoma.hex.typing.KeyGrid
import ly.anoma.hex.typing.KeyPoint
import ly.anoma.hex.typing.SwipeDecoder
import ly.anoma.hex.typing.SwipeReader

internal data class SwipeReplayModeResult(
    val mode: String,
    val evaluated: Int,
    val baseTop1: Int,
    val learnedTop1: Int,
    val baseTop3: Int,
    val learnedTop3: Int,
    val repaired: Int,
    val spoiled: Int,
) {
    val gainPp: Double get() = if (evaluated > 0) 100.0 * (learnedTop1 - baseTop1) / evaluated else 0.0
    val spoilOfRightRate: Double get() = if (baseTop1 > 0) spoiled.toDouble() / baseTop1 else 0.0
}

internal data class SwipeReplayResult(
    val evaluated: Int,
    val baseTop1: Int,
    val learnedTop1: Int,
    val baseTop3: Int,
    val learnedTop3: Int,
    val repaired: Int,
    val spoiled: Int,
    val byMode: List<SwipeReplayModeResult>,
) {
    val gainPp: Double get() = if (evaluated > 0) 100.0 * (learnedTop1 - baseTop1) / evaluated else 0.0
    val spoilOfRightRate: Double get() = if (baseTop1 > 0) spoiled.toDouble() / baseTop1 else 0.0
    val passesGate: Boolean get() = evaluated >= 20 && learnedTop1 > baseTop1 && spoilOfRightRate <= 0.006
}

/** Causal online learner for a person's own swipes: fits per-mode ridge-regularized affine + shrunk per-key
 * thumb offsets from observed swipe paths, plus a conservative candidate confusion prior, and replays chronologically
 * so sample i is always judged before it updates the model. */
internal class SwipeLearning(
    private val minSamplesToEngage: Int = 20,
    private val keyPriorN: Double = 8.0,
    private val maxOffsetPitches: Double = 0.45,
) {
    private class ModeState {
        var samples = 0
        val obsX = ArrayList<DoubleArray>()
        val obsY = ArrayList<DoubleArray>()
        val keySumX = HashMap<Char, Double>()
        val keySumY = HashMap<Char, Double>()
        val keyCount = HashMap<Char, Double>()
        val confusions = HashMap<Pair<String, String>, Int>()
    }

    private val modes = HashMap<String, ModeState>()

    fun observe(sample: SwipeSample) {
        if (sample.sign == SwipeSign.Deleted) return
        val target = sample.became.ifEmpty { sample.word }.lowercase(Locale.ROOT)
        val state = modes.getOrPut(sample.path.mode) { ModeState() }
        val path = sample.path
        if (path.xs.size < 2 || path.pitchX <= 0 || path.pitchY <= 0) return

        val seq = keySequence(target, path.keys)
        if (seq.length >= 2) {
            state.samples++
            recordPoint(state, seq.first(), path.keys, path.xs.first().toDouble(), path.ys.first().toDouble(), path.pitchX, path.pitchY, 2.0, 1.5, 1.0)
            recordPoint(state, seq.last(), path.keys, path.xs.last().toDouble(), path.ys.last().toDouble(), path.pitchX, path.pitchY, 2.0, 1.5, 1.0)
            for (m in 1 until seq.length - 1) {
                val cm = seq[m]
                val km = path.keys[cm] ?: continue
                var bestD = Double.POSITIVE_INFINITY
                var bx = km.x
                var by = km.y
                for (j in path.xs.indices) {
                    val dx = path.xs[j] - km.x
                    val dy = path.ys[j] - km.y
                    val d = dx * dx + dy * dy
                    if (d < bestD) { bestD = d; bx = path.xs[j].toDouble(); by = path.ys[j].toDouble() }
                }
                recordPoint(state, cm, path.keys, bx, by, path.pitchX, path.pitchY, 1.5, 1.2, 0.5)
            }
        }
        if ((sample.sign == SwipeSign.Picked || sample.sign == SwipeSign.Replaced) && sample.became.isNotEmpty()) {
            val wrong = normalizeWord(sample.word)
            val right = normalizeWord(sample.became)
            if (wrong != right) {
                val pair = wrong to right
                state.confusions[pair] = (state.confusions[pair] ?: 0) + 1
            }
        }
    }

    fun calibratedGrid(path: SwipePath): KeyGrid {
        val raw = rawGrid(path)
        val state = modes[path.mode] ?: return raw
        if (state.samples < minSamplesToEngage || state.obsX.size < 10) return raw

        val (ax, bx) = fitRidge1D(state.obsX, 50.0)
        val (ay, by) = fitRidge1D(state.obsY, 50.0)
        val maxDx = maxOffsetPitches * path.pitchX
        val maxDy = maxOffsetPitches * path.pitchY

        val shifted = LinkedHashMap<Char, KeyPoint>(path.keys.size)
        for ((ch, kp) in path.keys) {
            var sx = ax * kp.x + bx
            var sy = ay * kp.y + by
            val cnt = state.keyCount[ch] ?: 0.0
            if (cnt > 0.0) {
                val resX = (state.keySumX[ch] ?: 0.0) - cnt * (ax * kp.x + bx)
                val resY = (state.keySumY[ch] ?: 0.0) - cnt * (ay * kp.y + by)
                sx += resX / (cnt + keyPriorN)
                sy += resY / (cnt + keyPriorN)
            }
            shifted[ch] = KeyPoint(
                kp.x + sx.coerceIn(-maxDx, maxDx),
                kp.y + sy.coerceIn(-maxDy, maxDy),
            )
        }
        return swipeGridFor(KeyGrid(shifted, path.pitchX, path.pitchY, null), path)
    }

    fun adjustCandidates(mode: String, candidates: List<SwipeDecoder.Candidate>): List<SwipeDecoder.Candidate> {
        val state = modes[mode] ?: return candidates
        if (candidates.size < 2 || state.confusions.isEmpty()) return candidates
        val top = normalizeWord(candidates.first().text)
        return candidates.mapIndexed { idx, cand ->
            if (idx == 0) cand
            else {
                val count = state.confusions[top to normalizeWord(cand.text)] ?: 0
                if (count >= 2) {
                    val bonus = min(1.5, 0.5 * (count - 1))
                    cand.copy(cost = cand.cost - bonus)
                } else cand
            }
        }.sortedBy { it.cost }
    }

    private fun recordPoint(
        state: ModeState,
        letter: Char,
        keys: Map<Char, KeyPoint>,
        x: Double,
        y: Double,
        px: Double,
        py: Double,
        maxXPitches: Double,
        maxYPitches: Double,
        weight: Double,
    ) {
        val kp = keys[letter] ?: return
        val dx = x - kp.x
        val dy = y - kp.y
        if (abs(dx) >= maxXPitches * px || abs(dy) >= maxYPitches * py) return
        state.obsX += doubleArrayOf(kp.x, dx, weight)
        state.obsY += doubleArrayOf(kp.y, dy, weight)
        state.keySumX[letter] = (state.keySumX[letter] ?: 0.0) + weight * dx
        state.keySumY[letter] = (state.keySumY[letter] ?: 0.0) + weight * dy
        state.keyCount[letter] = (state.keyCount[letter] ?: 0.0) + weight
    }

    companion object {
        /** Causal replay over [samples]. Because [SwipeLog] keeps every misread swipe and only 1 in [SwipeLog.SHARE]
         * right swipes, each [SwipeSign.Right] sample is weighted by [rightWeight] (default [SwipeLog.SHARE] = 5)
         * so gain and spoil-of-right metrics are unbiased. */
        fun replay(
            samples: List<SwipeSample>,
            reader: SwipeReader,
            minSamplesToEngage: Int = 20,
            rightWeight: Int = SwipeLog.SHARE,
        ): SwipeReplayResult {
            val learner = SwipeLearning(minSamplesToEngage = minSamplesToEngage)
            class Acc {
                var eval = 0; var b1 = 0; var l1 = 0; var b3 = 0; var l3 = 0; var rep = 0; var sp = 0
            }
            val perMode = sortedMapOf<String, Acc>()
            var totalEval = 0; var b1 = 0; var l1 = 0; var b3 = 0; var l3 = 0; var rep = 0; var sp = 0

            for (sample in samples) {
                if (sample.sign == SwipeSign.Deleted) continue
                val truth = normalizeWord(sample.became.ifEmpty { sample.word })
                if (truth.length < 2 || sample.path.xs.size < 2) continue
                val path = sample.path
                val xs = DoubleArray(path.xs.size) { path.xs[it].toDouble() }
                val ys = DoubleArray(path.ys.size) { path.ys[it].toDouble() }
                val ts = DoubleArray(path.ms.size) { path.ms[it] / 1000.0 }

                val baseGrid = rawGrid(path)
                val baseRead = reader.ranked(reader.decode(xs, ys, ts, xs.size, baseGrid, null, 8).candidates)
                    .map(::normalizeWord)

                val learnedGrid = learner.calibratedGrid(path)
                val learnedRaw = reader.decode(xs, ys, ts, xs.size, learnedGrid, null, 8).candidates
                val learnedRead = reader.ranked(learner.adjustCandidates(path.mode, learnedRaw))
                    .map(::normalizeWord)

                val baseHit1 = baseRead.firstOrNull() == truth
                val learnedHit1 = learnedRead.firstOrNull() == truth
                val baseHit3 = baseRead.take(3).any { it == truth }
                val learnedHit3 = learnedRead.take(3).any { it == truth }

                val w = if (sample.sign == SwipeSign.Right) rightWeight else 1
                val acc = perMode.getOrPut(path.mode) { Acc() }
                totalEval += w; acc.eval += w
                if (baseHit1) { b1 += w; acc.b1 += w }
                if (learnedHit1) { l1 += w; acc.l1 += w }
                if (baseHit3) { b3 += w; acc.b3 += w }
                if (learnedHit3) { l3 += w; acc.l3 += w }
                if (!baseHit1 && learnedHit1) { rep += w; acc.rep += w }
                if (baseHit1 && !learnedHit1) { sp += w; acc.sp += w }

                learner.observe(sample)
            }

            return SwipeReplayResult(
                evaluated = totalEval,
                baseTop1 = b1,
                learnedTop1 = l1,
                baseTop3 = b3,
                learnedTop3 = l3,
                repaired = rep,
                spoiled = sp,
                byMode = perMode.map { (mode, a) ->
                    SwipeReplayModeResult(mode, a.eval, a.b1, a.l1, a.b3, a.l3, a.rep, a.sp)
                },
            )
        }

        private fun rawGrid(path: SwipePath) = swipeGridFor(KeyGrid(path.keys, path.pitchX, path.pitchY, null), path)

        private fun swipeGridFor(grid: KeyGrid, path: SwipePath): KeyGrid {
            val oneHanded = "one-handed" in path.mode
            val density = if (path.widthDp > 0) (path.pitchX * 10.0 / path.widthDp).toFloat() else 1f
            return ThumbWidth.swipeGrid(grid, density, oneHanded)
        }

        private fun normalizeWord(word: String) = word.trim().lowercase(Locale.ROOT).replace('\u2019', '\'')

        private fun keySequence(word: String, keys: Map<Char, KeyPoint>): String = buildString {
            for (ch in word) {
                val low = ch.lowercaseChar()
                if (low == '\'') continue
                val mapped = when {
                    low in keys -> low
                    else -> Normalizer.normalize(low.toString(), Normalizer.Form.NFD).firstOrNull()?.takeIf { it in keys }
                } ?: continue
                if (isEmpty() || last() != mapped) append(mapped)
            }
        }

        private fun fitRidge1D(obs: List<DoubleArray>, ridge: Double): Pair<Double, Double> {
            var sw = 0.0; var sx = 0.0; var sy = 0.0
            for (o in obs) {
                val w = o[2]
                sw += w; sx += w * o[0]; sy += w * o[1]
            }
            if (sw <= 1e-9) return 0.0 to 0.0
            val mx = sx / sw; val my = sy / sw
            var sxx = 0.0; var sxy = 0.0
            for (o in obs) {
                val w = o[2]; val dx = o[0] - mx
                sxx += w * dx * dx
                sxy += w * dx * (o[1] - my)
            }
            val a = sxy / (sxx + ridge * mx * mx * 0.01 + 1e-6)
            val b = my - a * mx
            return a to b
        }
    }
}
