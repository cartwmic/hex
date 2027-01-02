#include "swipelm.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__ANDROID__) || defined(HEX_SWIPELM_JNI)
#include <jni.h>
#endif

namespace hexlm {

namespace {

std::once_flag ggml_init_once;

void ensure_ggml_cpu_init() {
    std::call_once(ggml_init_once, []() { ggml_cpu_init(); });
}

std::string utf8_encode(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

uint32_t utf8_next(const std::string &s, size_t &i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        i += 1;
        return c;
    }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        i += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        i += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                      ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[i + 3]) & 0x3F);
        i += 4;
        return cp;
    }
    i += 1;
    return c;
}

bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0x00A0;
}

bool is_unicode_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    return false;
}

void gpt2_pretokenize_chunk(const std::string &s, std::vector<std::string> &out) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        if (s[i] == '\'' && i + 1 < n) {
            const char c1 = s[i + 1];
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out.push_back(s.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                const char c2 = s[i + 2];
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    out.push_back(s.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }
        size_t j = i;
        if (s[j] == ' ' && j + 1 < n) {
            size_t peek = j + 1;
            uint32_t next_cp = utf8_next(s, peek);
            if (is_unicode_letter(next_cp)) {
                j = peek;
                while (j < n) {
                    size_t p = j;
                    if (!is_unicode_letter(utf8_next(s, p))) break;
                    j = p;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            if (is_unicode_digit(next_cp)) {
                j = peek;
                while (j < n) {
                    size_t p = j;
                    if (!is_unicode_digit(utf8_next(s, p))) break;
                    j = p;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            if (!is_unicode_space(next_cp)) {
                j = peek;
                while (j < n) {
                    size_t p = j;
                    uint32_t cp = utf8_next(s, p);
                    if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_digit(cp)) break;
                    j = p;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
        }
        size_t p0 = i;
        uint32_t cp0 = utf8_next(s, p0);
        if (is_unicode_letter(cp0)) {
            j = p0;
            while (j < n) {
                size_t p = j;
                if (!is_unicode_letter(utf8_next(s, p))) break;
                j = p;
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_unicode_digit(cp0)) {
            j = p0;
            while (j < n) {
                size_t p = j;
                if (!is_unicode_digit(utf8_next(s, p))) break;
                j = p;
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (!is_unicode_space(cp0)) {
            j = p0;
            while (j < n) {
                size_t p = j;
                uint32_t cp = utf8_next(s, p);
                if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_digit(cp)) break;
                j = p;
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        size_t ws_end = p0;
        size_t last_ws = i;
        while (ws_end < n) {
            size_t p = ws_end;
            if (!is_unicode_space(utf8_next(s, p))) break;
            last_ws = ws_end;
            ws_end = p;
        }
        if (ws_end < n && last_ws > i) {
            out.push_back(s.substr(i, last_ws - i));
            i = last_ws;
        } else {
            out.push_back(s.substr(i, ws_end - i));
            i = ws_end;
        }
    }
}

void log_softmax_row(const float *logits, float *out, int n) {
    float mx = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::exp(static_cast<double>(logits[i] - mx));
    }
    const float lse = mx + static_cast<float>(std::log(sum));
    for (int i = 0; i < n; ++i) {
        out[i] = logits[i] - lse;
    }
}

float log_softmax_at(const float *logits, int n, int target) {
    float mx = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::exp(static_cast<double>(logits[i] - mx));
    }
    return logits[target] - (mx + static_cast<float>(std::log(sum)));
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct LayerWeights {
    ggml_tensor *attn_norm = nullptr;
    ggml_tensor *attn_q = nullptr;
    ggml_tensor *attn_k = nullptr;
    ggml_tensor *attn_v = nullptr;
    ggml_tensor *attn_output = nullptr;
    ggml_tensor *ffn_norm = nullptr;
    ggml_tensor *ffn_gate = nullptr;
    ggml_tensor *ffn_up = nullptr;
    ggml_tensor *ffn_down = nullptr;
};

}  // namespace

struct SwipeLm::Impl {
    void *mmap_addr = nullptr;
    size_t mmap_size = 0;
    gguf_context *gctx = nullptr;
    ggml_context *meta_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;

    ggml_backend_t backend = nullptr;
    ggml_threadpool_t threadpool = nullptr;
    int n_threads = 4;

    ggml_context *kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    ggml_gallocr_t galloc = nullptr;

    int n_embd = 0;
    int n_layer = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_embd_kv = 0;
    int n_ff = 0;
    int n_vocab = 0;
    int32_t bos_id = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 100000.0f;

    ggml_tensor *tok_embd = nullptr;
    ggml_tensor *output_norm = nullptr;
    ggml_tensor *output_w = nullptr;
    std::vector<LayerWeights> layers;

    std::vector<ggml_tensor *> k_cache;
    std::vector<ggml_tensor *> v_cache;

    std::array<std::string, 256> byte_encoder;
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, int32_t> merges;
    bool split_digits = true;

    std::vector<int32_t> cached_prefix;
    std::vector<float> cached_last_logp;
    size_t total_weight_bytes = 0;
    size_t total_kv_bytes = 0;
    size_t peak_scratch_bytes = 0;
    ScoreStats last_stats{};

    std::mutex lock;

    void init_byte_encoder() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            byte_encoder[b] = utf8_encode(direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++));
        }
    }

    void bpe_piece(const std::string &piece, std::vector<int32_t> &out) const {
        if (piece.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            syms.push_back(byte_encoder[b]);
        }
        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merges.find(syms[i] + " " + syms[i + 1]);
                if (it != merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == syms.size()) break;
            const std::string a = syms[best_idx];
            const std::string b = syms[best_idx + 1];
            const std::string merged = a + b;
            std::vector<std::string> next;
            next.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(syms[i]);
                    i += 1;
                }
            }
            syms.swap(next);
        }
        for (const auto &sym : syms) {
            auto it = vocab.find(sym);
            if (it != vocab.end()) out.push_back(it->second);
        }
    }

    std::vector<int32_t> encode(const std::string &text) const {
        std::vector<int32_t> ids;
        if (text.empty()) return ids;
        std::vector<std::string> chunks;
        if (split_digits) {
            size_t start = 0;
            for (size_t i = 0; i < text.size(); ++i) {
                if (text[i] >= '0' && text[i] <= '9') {
                    if (i > start) chunks.push_back(text.substr(start, i - start));
                    chunks.push_back(text.substr(i, 1));
                    start = i + 1;
                }
            }
            if (start < text.size()) chunks.push_back(text.substr(start));
        } else {
            chunks.push_back(text);
        }
        std::vector<std::string> pieces;
        for (const auto &chunk : chunks) {
            if (chunk.size() == 1 && chunk[0] >= '0' && chunk[0] <= '9') {
                pieces.push_back(chunk);
            } else {
                gpt2_pretokenize_chunk(chunk, pieces);
            }
        }
        for (const auto &p : pieces) {
            bpe_piece(p, ids);
        }
        return ids;
    }

    bool eval_tokens(const int32_t *tokens,
                     const int32_t *positions,
                     int n_tok,
                     int kv_write_start,
                     const float *mask_data,
                     bool last_logit_only,
                     std::vector<float> &out_logits) {
        const int n_kv = kv_write_start + n_tok;
        if (n_tok <= 0 || n_kv > MAX_CTX) return false;

        const size_t graph_mem = ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false);
        std::vector<uint8_t> ctx_buf(graph_mem);
        ggml_init_params params{ctx_buf.size(), ctx_buf.data(), true};
        ggml_context *ctx = ggml_init(params);
        if (!ctx) return false;

        ggml_cgraph *gf = ggml_new_graph_custom(ctx, 4096, false);

        ggml_tensor *inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
        ggml_tensor *inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
        ggml_tensor *inp_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tok);
        ggml_set_input(inp_tokens);
        ggml_set_input(inp_pos);
        ggml_set_input(inp_mask);

        ggml_tensor *cur = ggml_get_rows(ctx, tok_embd, inp_tokens);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        for (int l = 0; l < n_layer; ++l) {
            const auto &lw = layers[l];
            ggml_tensor *residual = cur;

            ggml_tensor *norm = ggml_rms_norm(ctx, cur, rms_eps);
            norm = ggml_mul(ctx, norm, lw.attn_norm);

            ggml_tensor *q = ggml_mul_mat(ctx, lw.attn_q, norm);
            ggml_tensor *k = ggml_mul_mat(ctx, lw.attn_k, norm);
            ggml_tensor *v = ggml_mul_mat(ctx, lw.attn_v, norm);

            q = ggml_reshape_3d(ctx, q, head_dim, n_head, n_tok);
            k = ggml_reshape_3d(ctx, k, head_dim, n_head_kv, n_tok);

            q = ggml_rope_ext(ctx, q, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                              0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                              0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor *k_dst = ggml_view_2d(ctx, k_cache[l], n_embd_kv, n_tok,
                                              k_cache[l]->nb[1],
                                              static_cast<size_t>(kv_write_start) * k_cache[l]->nb[1]);
            ggml_tensor *v_dst = ggml_view_2d(ctx, v_cache[l], n_embd_kv, n_tok,
                                              v_cache[l]->nb[1],
                                              static_cast<size_t>(kv_write_start) * v_cache[l]->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, k, n_embd_kv, n_tok), k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, v, v_dst));

            ggml_tensor *q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);
            const size_t es = ggml_element_size(k_cache[l]);
            ggml_tensor *k_view = ggml_view_3d(ctx, k_cache[l], head_dim, n_kv, n_head_kv,
                                               k_cache[l]->nb[1], head_dim * es, 0);
            ggml_tensor *v_view = ggml_view_3d(ctx, v_cache[l], head_dim, n_kv, n_head_kv,
                                               v_cache[l]->nb[1], head_dim * es, 0);

            ggml_tensor *kq = ggml_mul_mat(ctx, k_view, q_perm);
            kq = ggml_soft_max_ext(ctx, kq, inp_mask, kq_scale, 0.0f);

            ggml_tensor *v_t = ggml_cont(ctx, ggml_transpose(ctx, v_view));
            ggml_tensor *kqv = ggml_mul_mat(ctx, v_t, kq);
            ggml_tensor *kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);
            kqv_merged = ggml_cont_2d(ctx, kqv_merged, n_embd, n_tok);

            ggml_tensor *attn_out = ggml_mul_mat(ctx, lw.attn_output, kqv_merged);
            cur = ggml_add(ctx, residual, attn_out);

            ggml_tensor *ffn_res = cur;
            ggml_tensor *ffn_n = ggml_rms_norm(ctx, cur, rms_eps);
            ffn_n = ggml_mul(ctx, ffn_n, lw.ffn_norm);
            ggml_tensor *gate = ggml_silu(ctx, ggml_mul_mat(ctx, lw.ffn_gate, ffn_n));
            ggml_tensor *up = ggml_mul_mat(ctx, lw.ffn_up, ffn_n);
            ggml_tensor *down = ggml_mul_mat(ctx, lw.ffn_down, ggml_mul(ctx, gate, up));
            cur = ggml_add(ctx, ffn_res, down);
        }

        ggml_tensor *head_in = cur;
        int out_rows = n_tok;
        if (last_logit_only && n_tok > 1) {
            head_in = ggml_view_2d(ctx, cur, n_embd, 1, cur->nb[1],
                                   static_cast<size_t>(n_tok - 1) * cur->nb[1]);
            out_rows = 1;
        }
        head_in = ggml_rms_norm(ctx, head_in, rms_eps);
        head_in = ggml_mul(ctx, head_in, output_norm);
        ggml_tensor *logits = ggml_mul_mat(ctx, output_w, head_in);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            ggml_free(ctx);
            return false;
        }
        const size_t sb = ggml_gallocr_get_buffer_size(galloc, 0);
        if (sb > peak_scratch_bytes) peak_scratch_bytes = sb;

        ggml_backend_tensor_set(inp_tokens, tokens, 0, sizeof(int32_t) * n_tok);
        ggml_backend_tensor_set(inp_pos, positions, 0, sizeof(int32_t) * n_tok);
        ggml_backend_tensor_set(inp_mask, mask_data, 0, sizeof(float) * n_kv * n_tok);

        if (threadpool) ggml_threadpool_resume(threadpool);
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (threadpool) ggml_threadpool_pause(threadpool);

        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            return false;
        }

        out_logits.resize(static_cast<size_t>(n_vocab) * out_rows);
        ggml_backend_tensor_get(logits, out_logits.data(), 0, sizeof(float) * out_logits.size());
        ggml_free(ctx);
        return true;
    }

    bool ensure_prefix(const std::string &prefix, ScoreStats *stats) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> target;
        target.push_back(bos_id);
        if (!prefix.empty()) {
            auto p_ids = encode(prefix);
            target.insert(target.end(), p_ids.begin(), p_ids.end());
        }
        const int max_prefix = MAX_CTX - 64;
        if (static_cast<int>(target.size()) > max_prefix) {
            const int excess = static_cast<int>(target.size()) - max_prefix;
            const size_t drop = static_cast<size_t>(((excess + 47) / 48) * 48);
            std::vector<int32_t> trimmed;
            trimmed.reserve(target.size() - drop);
            trimmed.push_back(bos_id);
            trimmed.insert(trimmed.end(), target.begin() + 1 + drop, target.end());
            target.swap(trimmed);
        }

        size_t common = 0;
        while (common < cached_prefix.size() && common < target.size() && cached_prefix[common] == target[common]) {
            ++common;
        }
        if (common == target.size() && cached_prefix.size() == target.size() && !cached_last_logp.empty()) {
            if (stats) {
                stats->prefix_new_tokens = 0;
                stats->prefix_ms = elapsed_ms(t0);
            }
            return true;
        }
        if (common == target.size() && common > 0) {
            common = target.size() - 1;
        }

        const int n_past = static_cast<int>(common);
        const int n_new = static_cast<int>(target.size()) - n_past;
        const int n_kv = n_past + n_new;
        std::vector<int32_t> pos(n_new);
        std::vector<float> mask(static_cast<size_t>(n_kv) * n_new, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < n_new; ++i) {
            pos[i] = n_past + i;
            for (int j = 0; j <= n_past + i; ++j) {
                mask[static_cast<size_t>(i) * n_kv + j] = 0.0f;
            }
        }
        std::vector<float> logits;
        if (!eval_tokens(target.data() + n_past, pos.data(), n_new, n_past, mask.data(), true, logits)) {
            cached_prefix.clear();
            cached_last_logp.clear();
            return false;
        }
        cached_last_logp.resize(n_vocab);
        log_softmax_row(logits.data(), cached_last_logp.data(), n_vocab);
        cached_prefix = std::move(target);
        if (stats) {
            stats->prefix_new_tokens = n_new;
            stats->prefix_ms = elapsed_ms(t0);
        }
        return true;
    }

    void close() {
        cached_prefix.clear();
        cached_last_logp.clear();
        layers.clear();
        k_cache.clear();
        v_cache.clear();
        if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
        if (kv_buf) { ggml_backend_buffer_free(kv_buf); kv_buf = nullptr; }
        if (kv_ctx) { ggml_free(kv_ctx); kv_ctx = nullptr; }
        if (threadpool) { ggml_threadpool_free(threadpool); threadpool = nullptr; }
        if (backend) { ggml_backend_free(backend); backend = nullptr; }
        if (weight_buf) { ggml_backend_buffer_free(weight_buf); weight_buf = nullptr; }
        if (meta_ctx) { ggml_free(meta_ctx); meta_ctx = nullptr; }
        if (gctx) { gguf_free(gctx); gctx = nullptr; }
        if (mmap_addr) { munmap(mmap_addr, mmap_size); mmap_addr = nullptr; mmap_size = 0; }
        vocab.clear();
        merges.clear();
        total_weight_bytes = 0;
        total_kv_bytes = 0;
        peak_scratch_bytes = 0;
    }
};

SwipeLm::SwipeLm() : impl_(new Impl()) {
    impl_->init_byte_encoder();
}

SwipeLm::~SwipeLm() {
    unload();
    delete impl_;
}

bool SwipeLm::load(const std::string &gguf_path, int n_threads) {
    std::lock_guard<std::mutex> guard(impl_->lock);
    impl_->close();
    ensure_ggml_cpu_init();

    const int fd = open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }
    impl_->mmap_size = static_cast<size_t>(st.st_size);
    void *addr = mmap(nullptr, impl_->mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (addr == MAP_FAILED) {
        impl_->mmap_size = 0;
        return false;
    }
    impl_->mmap_addr = addr;

    gguf_init_params gparams{true, &impl_->meta_ctx};
    impl_->gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!impl_->gctx || !impl_->meta_ctx) {
        impl_->close();
        return false;
    }

    auto get_u32 = [&](const char *key, uint32_t def) -> uint32_t {
        const int64_t k = gguf_find_key(impl_->gctx, key);
        if (k < 0) return def;
        const auto t = gguf_get_kv_type(impl_->gctx, k);
        if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(impl_->gctx, k);
        if (t == GGUF_TYPE_INT32) return static_cast<uint32_t>(gguf_get_val_i32(impl_->gctx, k));
        return def;
    };
    auto get_f32 = [&](const char *key, float def) -> float {
        const int64_t k = gguf_find_key(impl_->gctx, key);
        if (k < 0) return def;
        return gguf_get_kv_type(impl_->gctx, k) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(impl_->gctx, k) : def;
    };

    impl_->n_embd = static_cast<int>(get_u32("llama.embedding_length", 0));
    impl_->n_layer = static_cast<int>(get_u32("llama.block_count", 0));
    impl_->n_head = static_cast<int>(get_u32("llama.attention.head_count", 0));
    impl_->n_head_kv = static_cast<int>(get_u32("llama.attention.head_count_kv", impl_->n_head));
    impl_->n_ff = static_cast<int>(get_u32("llama.feed_forward_length", 0));
    impl_->rms_eps = get_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    impl_->rope_theta = get_f32("llama.rope.freq_base", 100000.0f);
    impl_->bos_id = static_cast<int32_t>(get_u32("tokenizer.ggml.bos_token_id", 0));

    if (impl_->n_embd <= 0 || impl_->n_layer <= 0 || impl_->n_head <= 0 ||
        impl_->n_head_kv <= 0 || (impl_->n_embd % impl_->n_head) != 0 ||
        (impl_->n_head % impl_->n_head_kv) != 0) {
        impl_->close();
        return false;
    }
    impl_->head_dim = impl_->n_embd / impl_->n_head;
    impl_->n_embd_kv = impl_->head_dim * impl_->n_head_kv;

    const size_t data_off = gguf_get_data_offset(impl_->gctx);
    const int64_t n_tensors = gguf_get_n_tensors(impl_->gctx);
    impl_->weight_buf = ggml_backend_cpu_buffer_from_ptr(impl_->mmap_addr, impl_->mmap_size);
    size_t weight_sum = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *name = gguf_get_tensor_name(impl_->gctx, i);
        const size_t off = data_off + gguf_get_tensor_offset(impl_->gctx, i);
        ggml_tensor *t = ggml_get_tensor(impl_->meta_ctx, name);
        if (!t) { impl_->close(); return false; }
        const size_t nb = ggml_nbytes(t);
        if (off > impl_->mmap_size || nb > impl_->mmap_size - off) {
            impl_->close();
            return false;
        }
        t->buffer = impl_->weight_buf;
        t->data = static_cast<uint8_t *>(impl_->mmap_addr) + off;
        weight_sum += nb;
    }
    impl_->total_weight_bytes = weight_sum;

    impl_->tok_embd = ggml_get_tensor(impl_->meta_ctx, "token_embd.weight");
    impl_->output_norm = ggml_get_tensor(impl_->meta_ctx, "output_norm.weight");
    impl_->output_w = ggml_get_tensor(impl_->meta_ctx, "output.weight");
    if (!impl_->output_w) impl_->output_w = impl_->tok_embd;
    if (!impl_->tok_embd || !impl_->output_norm || !impl_->output_w) {
        impl_->close();
        return false;
    }
    impl_->n_vocab = static_cast<int>(impl_->tok_embd->ne[1]);

    impl_->layers.resize(impl_->n_layer);
    char name_buf[128];
    for (int l = 0; l < impl_->n_layer; ++l) {
        auto &lw = impl_->layers[l];
        auto need = [&](const char *suffix) -> ggml_tensor * {
            std::snprintf(name_buf, sizeof(name_buf), "blk.%d.%s", l, suffix);
            return ggml_get_tensor(impl_->meta_ctx, name_buf);
        };
        lw.attn_norm = need("attn_norm.weight");
        lw.attn_q = need("attn_q.weight");
        lw.attn_k = need("attn_k.weight");
        lw.attn_v = need("attn_v.weight");
        lw.attn_output = need("attn_output.weight");
        lw.ffn_norm = need("ffn_norm.weight");
        lw.ffn_gate = need("ffn_gate.weight");
        lw.ffn_up = need("ffn_up.weight");
        lw.ffn_down = need("ffn_down.weight");
        if (!lw.attn_norm || !lw.attn_q || !lw.attn_k || !lw.attn_v || !lw.attn_output ||
            !lw.ffn_norm || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) {
            impl_->close();
            return false;
        }
    }

    const int64_t tok_key = gguf_find_key(impl_->gctx, "tokenizer.ggml.tokens");
    const int64_t mrg_key = gguf_find_key(impl_->gctx, "tokenizer.ggml.merges");
    if (tok_key < 0 || mrg_key < 0) {
        impl_->close();
        return false;
    }
    const size_t n_toks = gguf_get_arr_n(impl_->gctx, tok_key);
    impl_->vocab.reserve(n_toks * 2);
    for (size_t i = 0; i < n_toks; ++i) {
        impl_->vocab[gguf_get_arr_str(impl_->gctx, tok_key, i)] = static_cast<int32_t>(i);
    }
    const size_t n_mrgs = gguf_get_arr_n(impl_->gctx, mrg_key);
    impl_->merges.reserve(n_mrgs * 2);
    for (size_t i = 0; i < n_mrgs; ++i) {
        impl_->merges[gguf_get_arr_str(impl_->gctx, mrg_key, i)] = static_cast<int32_t>(i);
    }

    impl_->backend = ggml_backend_cpu_init();
    if (!impl_->backend) {
        impl_->close();
        return false;
    }
    impl_->n_threads = std::max(1, n_threads);
    if (impl_->n_threads > 1) {
        auto tp_params = ggml_threadpool_params_default(impl_->n_threads);
        tp_params.paused = true;
        impl_->threadpool = ggml_threadpool_new(&tp_params);
        if (impl_->threadpool) {
            ggml_backend_cpu_set_threadpool(impl_->backend, impl_->threadpool);
        }
    }
    ggml_backend_cpu_set_n_threads(impl_->backend, impl_->n_threads);

    ggml_init_params kv_params{ggml_tensor_overhead() * (2 * impl_->n_layer + 8), nullptr, true};
    impl_->kv_ctx = ggml_init(kv_params);
    if (!impl_->kv_ctx) {
        impl_->close();
        return false;
    }
    impl_->k_cache.resize(impl_->n_layer);
    impl_->v_cache.resize(impl_->n_layer);
    for (int l = 0; l < impl_->n_layer; ++l) {
        impl_->k_cache[l] = ggml_new_tensor_2d(impl_->kv_ctx, GGML_TYPE_F16, impl_->n_embd_kv, MAX_CTX);
        impl_->v_cache[l] = ggml_new_tensor_2d(impl_->kv_ctx, GGML_TYPE_F16, impl_->n_embd_kv, MAX_CTX);
    }
    impl_->kv_buf = ggml_backend_alloc_ctx_tensors(impl_->kv_ctx, impl_->backend);
    if (!impl_->kv_buf) {
        impl_->close();
        return false;
    }
    impl_->total_kv_bytes = ggml_backend_buffer_get_size(impl_->kv_buf);
    impl_->galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!impl_->galloc) {
        impl_->close();
        return false;
    }
    return true;
}

void SwipeLm::unload() {
    std::lock_guard<std::mutex> guard(impl_->lock);
    impl_->close();
}

bool SwipeLm::is_loaded() const {
    return impl_->backend != nullptr;
}

std::vector<int32_t> SwipeLm::tokenize(const std::string &text) const {
    return impl_->encode(text);
}

bool SwipeLm::prepare_prefix(const std::string &prefix, ScoreStats *stats) {
    std::lock_guard<std::mutex> guard(impl_->lock);
    if (!impl_->backend) return false;
    const auto t0 = std::chrono::steady_clock::now();
    ScoreStats local_stats{};
    const bool ok = impl_->ensure_prefix(prefix, &local_stats);
    local_stats.total_ms = elapsed_ms(t0);
    impl_->last_stats = local_stats;
    if (stats) *stats = local_stats;
    return ok;
}

bool SwipeLm::score_candidates(const std::string &prefix,
                               const std::vector<std::string> &candidates,
                               std::vector<float> &out_logprobs,
                               ScoreStats *stats,
                               bool sequential_mode) {
    std::lock_guard<std::mutex> guard(impl_->lock);
    if (!impl_->backend) return false;
    const auto t_total = std::chrono::steady_clock::now();
    ScoreStats local_stats{};
    if (!impl_->ensure_prefix(prefix, &local_stats)) return false;

    const int n_cand = static_cast<int>(candidates.size());
    out_logprobs.assign(n_cand, -20.0f);
    std::vector<std::vector<int32_t>> cand_ids(n_cand);
    for (int i = 0; i < n_cand; ++i) {
        const std::string s = prefix.empty() ? candidates[i] : (" " + candidates[i]);
        cand_ids[i] = impl_->encode(s);
        if (!cand_ids[i].empty()) {
            const int32_t first = cand_ids[i][0];
            if (first >= 0 && first < impl_->n_vocab) {
                out_logprobs[i] = impl_->cached_last_logp[first];
            }
        }
    }

    const int prefix_len = static_cast<int>(impl_->cached_prefix.size());
    const auto t_cont = std::chrono::steady_clock::now();

    bool run_sequential = sequential_mode;
    if (!run_sequential) {
        struct TrieNode {
            int32_t token;
            int parent;
            int depth;
        };
        std::vector<TrieNode> nodes;
        std::vector<std::vector<int>> cand_node_idx(n_cand);
        for (int i = 0; i < n_cand; ++i) {
            const auto &ids = cand_ids[i];
            if (ids.size() <= 1) continue;
            int parent = -1;
            for (size_t k = 0; k + 1 < ids.size(); ++k) {
                int found = -1;
                for (int u = 0; u < static_cast<int>(nodes.size()); ++u) {
                    if (nodes[u].parent == parent && nodes[u].token == ids[k]) {
                        found = u;
                        break;
                    }
                }
                if (found < 0) {
                    found = static_cast<int>(nodes.size());
                    nodes.push_back({ids[k], parent, static_cast<int>(k)});
                }
                cand_node_idx[i].push_back(found);
                parent = found;
            }
        }
        if (!nodes.empty()) {
            const int m = static_cast<int>(nodes.size());
            if (prefix_len + m > MAX_CTX) {
                run_sequential = true;
            } else {
                const int n_kv = prefix_len + m;
                std::vector<int32_t> toks(m);
                std::vector<int32_t> pos(m);
                std::vector<float> mask(static_cast<size_t>(n_kv) * m, -std::numeric_limits<float>::infinity());
                for (int u = 0; u < m; ++u) {
                    toks[u] = nodes[u].token;
                    pos[u] = prefix_len + nodes[u].depth;
                    for (int j = 0; j < prefix_len; ++j) {
                        mask[static_cast<size_t>(u) * n_kv + j] = 0.0f;
                    }
                    for (int anc = u; anc >= 0; anc = nodes[anc].parent) {
                        mask[static_cast<size_t>(u) * n_kv + (prefix_len + anc)] = 0.0f;
                    }
                }
                std::vector<float> logits;
                if (!impl_->eval_tokens(toks.data(), pos.data(), m, prefix_len, mask.data(), false, logits)) {
                    return false;
                }
                local_stats.cont_tokens = m;
                local_stats.cont_passes = 1;
                for (int i = 0; i < n_cand; ++i) {
                    const auto &ids = cand_ids[i];
                    for (size_t k = 0; k < cand_node_idx[i].size(); ++k) {
                        const int u = cand_node_idx[i][k];
                        if (ids[k + 1] < 0 || ids[k + 1] >= impl_->n_vocab) return false;
                        out_logprobs[i] += log_softmax_at(logits.data() + static_cast<size_t>(u) * impl_->n_vocab,
                                                          impl_->n_vocab, ids[k + 1]);
                    }
                }
            }
        }
    }
    if (run_sequential) {
        for (int i = 0; i < n_cand; ++i) {
            const auto &ids = cand_ids[i];
            if (ids.size() <= 1) continue;
            const int m = static_cast<int>(ids.size()) - 1;
            const int n_kv = prefix_len + m;
            std::vector<int32_t> pos(m);
            std::vector<float> mask(static_cast<size_t>(n_kv) * m, -std::numeric_limits<float>::infinity());
            for (int k = 0; k < m; ++k) {
                pos[k] = prefix_len + k;
                for (int j = 0; j <= prefix_len + k; ++j) {
                    mask[static_cast<size_t>(k) * n_kv + j] = 0.0f;
                }
            }
            std::vector<float> logits;
            if (!impl_->eval_tokens(ids.data(), pos.data(), m, prefix_len, mask.data(), false, logits)) {
                return false;
            }
            local_stats.cont_tokens += m;
            local_stats.cont_passes += 1;
            for (int k = 0; k < m; ++k) {
                if (ids[k + 1] < 0 || ids[k + 1] >= impl_->n_vocab) return false;
                out_logprobs[i] += log_softmax_at(logits.data() + static_cast<size_t>(k) * impl_->n_vocab,
                                                  impl_->n_vocab, ids[k + 1]);
            }
        }
    }

    local_stats.cont_ms = elapsed_ms(t_cont);
    local_stats.total_ms = elapsed_ms(t_total);
    impl_->last_stats = local_stats;
    if (stats) *stats = local_stats;
    return true;
}

size_t SwipeLm::weight_bytes() const { return impl_->total_weight_bytes; }
size_t SwipeLm::kv_bytes() const { return impl_->total_kv_bytes; }
size_t SwipeLm::scratch_bytes() const { return impl_->peak_scratch_bytes; }
int SwipeLm::vocab_size() const { return impl_->n_vocab; }
int SwipeLm::n_layers() const { return impl_->n_layer; }

}  // namespace hexlm

#if defined(__ANDROID__) || defined(HEX_SWIPELM_JNI)

namespace {
struct JniHandle {
    hexlm::SwipeLm lm;
    hexlm::ScoreStats last{};
};

bool jbytes_to_string(JNIEnv *env, jbyteArray arr, std::string &out) {
    if (!arr) return false;
    const jsize len = env->GetArrayLength(arr);
    if (len < 0) return false;
    if (len == 0) {
        out.clear();
        return true;
    }
    jbyte *bytes = env->GetByteArrayElements(arr, nullptr);
    if (!bytes) return false;
    out.assign(reinterpret_cast<const char *>(bytes), static_cast<size_t>(len));
    env->ReleaseByteArrayElements(arr, bytes, JNI_ABORT);
    return true;
}
}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_ly_anoma_hex_typing_SwipeLm_nativeLoad(JNIEnv *env, jobject, jstring jpath, jint threads) {
    try {
        if (!jpath) return 0;
        const char *cpath = env->GetStringUTFChars(jpath, nullptr);
        if (!cpath) return 0;
        std::string path(cpath);
        env->ReleaseStringUTFChars(jpath, cpath);
        auto *h = new JniHandle();
        if (!h->lm.load(path, threads)) {
            delete h;
            return 0;
        }
        return reinterpret_cast<jlong>(h);
    } catch (...) {
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_ly_anoma_hex_typing_SwipeLm_nativeFree(JNIEnv *, jobject, jlong handle) {
    try {
        delete reinterpret_cast<JniHandle *>(handle);
    } catch (...) {}
}

extern "C" JNIEXPORT jboolean JNICALL
Java_ly_anoma_hex_typing_SwipeLm_nativePrepare(JNIEnv *env, jobject, jlong handle, jbyteArray jprefix) {
    try {
        auto *h = reinterpret_cast<JniHandle *>(handle);
        if (!h || !jprefix) return JNI_FALSE;
        std::string prefix;
        if (!jbytes_to_string(env, jprefix, prefix)) return JNI_FALSE;
        return h->lm.prepare_prefix(prefix, &h->last) ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_ly_anoma_hex_typing_SwipeLm_nativeScore(JNIEnv *env, jobject, jlong handle, jbyteArray jprefix, jobjectArray jcands) {
    try {
        auto *h = reinterpret_cast<JniHandle *>(handle);
        if (!h || !jprefix || !jcands) return nullptr;
        std::string prefix;
        if (!jbytes_to_string(env, jprefix, prefix)) return nullptr;
        const jsize n = env->GetArrayLength(jcands);
        if (n < 2 || n > 16) return nullptr;
        std::vector<std::string> cands;
        cands.reserve(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            auto jarr = static_cast<jbyteArray>(env->GetObjectArrayElement(jcands, i));
            if (!jarr) return nullptr;
            std::string s;
            const bool ok = jbytes_to_string(env, jarr, s);
            env->DeleteLocalRef(jarr);
            if (!ok) return nullptr;
            cands.push_back(std::move(s));
        }
        std::vector<float> scores;
        if (!h->lm.score_candidates(prefix, cands, scores, &h->last, false)) return nullptr;
        jfloatArray out = env->NewFloatArray(n);
        if (!out) return nullptr;
        env->SetFloatArrayRegion(out, 0, n, scores.data());
        return out;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_ly_anoma_hex_typing_SwipeLm_nativeTimings(JNIEnv *env, jobject, jlong handle) {
    try {
        auto *h = reinterpret_cast<JniHandle *>(handle);
        if (!h) return nullptr;
        const double vals[9] = {
            h->last.prefix_ms,
            h->last.cont_ms,
            h->last.total_ms,
            static_cast<double>(h->last.prefix_new_tokens),
            static_cast<double>(h->last.cont_tokens),
            static_cast<double>(h->last.cont_passes),
            static_cast<double>(h->lm.weight_bytes()) / (1024.0 * 1024.0),
            static_cast<double>(h->lm.kv_bytes()) / (1024.0 * 1024.0),
            static_cast<double>(h->lm.scratch_bytes()) / (1024.0 * 1024.0),
        };
        jdoubleArray out = env->NewDoubleArray(9);
        if (!out) return nullptr;
        env->SetDoubleArrayRegion(out, 0, 9, vals);
        return out;
    } catch (...) {
        return nullptr;
    }
}

#endif
