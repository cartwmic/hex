// Host parity and edge-case test for android/app/src/main/cpp/swipelm.cpp.
// Build against whisper.cpp's ggml libraries (same as the Android build) and run with a GGUF model path:
//   ./test_swipelm_parity /path/to/SmolLM2-135M-Q8_0.gguf
#include "swipelm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int failures = 0;

static void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];

    hexlm::SwipeLm tree_lm;
    hexlm::SwipeLm seq_lm;
    if (!tree_lm.load(model_path, 4) || !seq_lm.load(model_path, 4)) {
        std::fprintf(stderr, "FAIL: could not load %s\n", model_path.c_str());
        return 1;
    }

    struct Case {
        std::string name;
        std::string prefix;
        std::vector<std::string> cands;
    };
    const std::vector<Case> cases = {
        {"basic", "she bought", {"herself", "held", "hard", "here", "heard", "her", "help", "head"}},
        {"contractions", "i told him you", {"can't", "came", "won't", "don't", "couldn't", "wouldn't"}},
        {"digits_and_punct", "meet at 3:30 pm near", {"the", "main", "12th", "2nd", "station", "street"}},
        {"emoji_utf8", "great job \xF0\x9F\x91\x8D see you", {"tomorrow", "tonight", "today", "soon", "there"}},
        {"trailing_space", "we waited for the morning ", {"train", "rain", "trail", "grain", "brain"}},
        {"multitoken_shared_prefix", "the researcher studied", {"neurobiology", "neuroscience", "neurology", "neurotoxin", "neutral"}},
    };

    // 1. Tree-attention vs sequential vs fresh full re-evaluation parity.
    for (const auto &tc : cases) {
        std::vector<float> s_tree, s_seq, s_fresh;
        hexlm::ScoreStats st_tree{}, st_seq{};
        check(tree_lm.prepare_prefix(tc.prefix, &st_tree), (tc.name + ": tree prepare").c_str());
        check(tree_lm.score_candidates(tc.prefix, tc.cands, s_tree, &st_tree, false), (tc.name + ": tree score").c_str());
        check(seq_lm.score_candidates(tc.prefix, tc.cands, s_seq, &st_seq, true), (tc.name + ": seq score").c_str());

        hexlm::SwipeLm fresh_lm;
        check(fresh_lm.load(model_path, 4), (tc.name + ": fresh load").c_str());
        check(fresh_lm.score_candidates(tc.prefix, tc.cands, s_fresh, nullptr, true), (tc.name + ": fresh score").c_str());

        check(s_tree.size() == tc.cands.size(), (tc.name + ": size").c_str());
        for (size_t i = 0; i < tc.cands.size(); ++i) {
            check(std::isfinite(s_tree[i]), (tc.name + ": finite").c_str());
            const float d_seq = std::fabs(s_tree[i] - s_seq[i]);
            const float d_fresh = std::fabs(s_tree[i] - s_fresh[i]);
            if (d_seq > 1e-3f || d_fresh > 1e-3f) {
                std::fprintf(stderr, "FAIL [%s] cand=%s tree=%.6f seq=%.6f fresh=%.6f\n",
                             tc.name.c_str(), tc.cands[i].c_str(), s_tree[i], s_seq[i], s_fresh[i]);
                ++failures;
            }
        }
    }

    // 2. Context chunk trimming over > 192 tokens with varied words: must reuse cached prefix on the next swipe.
    std::string long_prefix;
    for (int i = 0; i < 200; ++i) {
        if (i) long_prefix += ' ';
        long_prefix += "w" + std::to_string(i);
    }
    std::vector<float> s_long1, s_long2;
    hexlm::ScoreStats st1{}, st2{};
    check(tree_lm.score_candidates(long_prefix, {"here", "there", "where"}, s_long1, &st1, false), "long prefix 1");
    check(tree_lm.score_candidates(long_prefix + " here", {"now", "not", "new"}, s_long2, &st2, false), "long prefix 2");
    check(st2.prefix_new_tokens <= 4, "chunk trim avoids full prefix re-eval on next swipe");

    // 3. Tree-node overflow fallback (> MAX_CTX total slots): must fall back to sequential without deadlocking.
    std::vector<std::string> many_multi;
    for (int i = 0; i < 16; ++i) {
        many_multi.push_back("untranslatable_" + std::to_string(i) + "_xyzqwk");
    }
    std::vector<float> s_over;
    hexlm::ScoreStats st_over{};
    check(tree_lm.score_candidates(long_prefix, many_multi, s_over, &st_over, false), "overflow sequential fallback");
    check(s_over.size() == many_multi.size(), "overflow output size");
    for (float v : s_over) check(std::isfinite(v), "overflow finite score");

    if (failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", failures);
        return 1;
    }
    std::printf("PASS: all %zu cases + chunk-trim parity checks succeeded\n", cases.size());
    return 0;
}
