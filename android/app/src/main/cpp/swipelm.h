#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hexlm {

struct ScoreStats {
    double prefix_ms = 0.0;
    double cont_ms = 0.0;
    double total_ms = 0.0;
    int prefix_new_tokens = 0;
    int cont_tokens = 0;
    int cont_passes = 0;
};

class SwipeLm {
public:
    static constexpr int MAX_CTX = 256;

    SwipeLm();
    ~SwipeLm();
    SwipeLm(const SwipeLm &) = delete;
    SwipeLm &operator=(const SwipeLm &) = delete;

    bool load(const std::string &gguf_path, int n_threads = 4);
    void unload();
    bool is_loaded() const;

    std::vector<int32_t> tokenize(const std::string &text) const;

    bool prepare_prefix(const std::string &prefix, ScoreStats *stats = nullptr);
    bool score_candidates(const std::string &prefix,
                          const std::vector<std::string> &candidates,
                          std::vector<float> &out_logprobs,
                          ScoreStats *stats = nullptr,
                          bool sequential_mode = false);

    size_t weight_bytes() const;
    size_t kv_bytes() const;
    size_t scratch_bytes() const;
    int vocab_size() const;
    int n_layers() const;

private:
    struct Impl;
    Impl *impl_;
};

}  // namespace hexlm
