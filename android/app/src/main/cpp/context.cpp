// Google BERT Tiny, inference only. The exact F32 safetensors file is pinned and
// checked at build time. Read its tensors in file order from the mapped asset.
// Only the mask needs the prediction head, and only visible words need logits.
#include <jni.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int H = 128, V = 30522, HEAD = H / 2, MAX_CHOICES = 8;
using Row = float[H];

float dot(const float *a, const float *b, int n) {
    float sum = 0;
#pragma clang loop vectorize(enable) interleave(enable)
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

struct Norm {
    Row bias, scale;
    void apply(float *x) const {
        float mean = 0;
        for (int i = 0; i < H; ++i) mean += x[i];
        mean /= H;
        for (int i = 0; i < H; ++i) x[i] -= mean;
        const float inv = 1.f / std::sqrt(dot(x, x, H) / H + 1e-12f);
        for (int i = 0; i < H; ++i) x[i] = x[i] * inv * scale[i] + bias[i];
    }
};

template<int In, int Out> struct Dense {
    float bias[Out], weight[Out][In];
    void apply(const float *x, float *out, const float *residual = nullptr) const {
        for (int i = 0; i < Out; ++i)
            out[i] = dot(weight[i], x, In) + bias[i] + (residual ? residual[i] : 0.f);
    }
};
template<int N> void gelu(float (&x)[N]) {
    for (float &v : x) v *= .5f * (1.f + std::erf(v * .7071067811865475f));
}

struct Layer {
    Norm attention;
    Dense<H,H> project, key, query, value;
    Dense<H,4*H> expand;
    Norm output;
    Dense<4*H,H> reduce;

    void run(float *states, int n) const {
        std::vector<float> keys(n*H), values(n*H), weights(n);
        for (int i = 0; i < n; ++i) {
            key.apply(states+i*H, keys.data()+i*H);
            value.apply(states+i*H, values.data()+i*H);
        }
        for (int i = 0; i < n; ++i) {
            float *x = states+i*H;
            Row q, joined{}, temp;
            query.apply(x, q);
            for (int h : {0, HEAD}) {
                for (int j = 0; j < n; ++j)
                    weights[j] = dot(q+h, keys.data()+j*H+h, HEAD) / 8.f;
                const float peak = *std::max_element(weights.begin(), weights.end());
                float sum = 0;
                for (auto &w : weights) sum += (w = std::exp(w-peak));
                for (int j = 0; j < n; ++j) {
                    const float p = weights[j]/sum;
                    for (int k = h; k < h+HEAD; ++k) joined[k] += p * values[j*H+k];
                }
            }
            project.apply(joined, temp, x);
            attention.apply(temp);
            float wide[4*H];
            expand.apply(temp, wide);
            gelu(wide);
            reduce.apply(wide, x, temp);
            output.apply(x);
        }
    }
};

struct Model {
    Norm embedding;
    Row position[512], type[2], word[V];
    Layer layer[2];
    Dense<H,H> unusedPooler;
    float bias[V];
    Norm prediction;
    Dense<H,H> transform;
    Dense<H,2> unusedRelationship;
};
static_assert(sizeof(Model) == 17733872);
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_ly_anoma_hex_typing_SentenceModel_logits(JNIEnv *env, jobject, jobject asset,
                                             jintArray tokens, jintArray choices) {
    constexpr int header = 5272; // 8-byte length and 5264 bytes of metadata
    const int n = env->GetArrayLength(tokens), m = env->GetArrayLength(choices);
    if (n < 4 || n > 512 || m < 2 || m > MAX_CHOICES ||
        env->GetDirectBufferCapacity(asset) != header + sizeof(Model)) return nullptr;
    auto bytes = static_cast<const char *>(env->GetDirectBufferAddress(asset));
    if (!bytes) return nullptr;
    const auto &model = *reinterpret_cast<const Model *>(bytes + header);
    jint ids[512], words[MAX_CHOICES];
    env->GetIntArrayRegion(tokens, 0, n, ids);
    env->GetIntArrayRegion(choices, 0, m, words);
    std::vector<float> states(n*H);
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= V) return nullptr;
        auto x = states.data()+i*H;
        for (int j = 0; j < H; ++j)
            x[j] = model.word[ids[i]][j] + model.type[0][j] + model.position[i][j];
        model.embedding.apply(x);
    }
    for (const auto &layer : model.layer) layer.run(states.data(), n);
    Row mask;
    model.transform.apply(states.data()+(n-3)*H, mask);
    gelu(mask);
    model.prediction.apply(mask);
    float scores[MAX_CHOICES];
    for (int i = 0; i < m; ++i) {
        if (words[i] < 0 || words[i] >= V) return nullptr;
        scores[i] = model.bias[words[i]] + dot(model.word[words[i]], mask, H);
    }
    auto result = env->NewFloatArray(m);
    if (result) env->SetFloatArrayRegion(result, 0, m, scores);
    return result;
}
