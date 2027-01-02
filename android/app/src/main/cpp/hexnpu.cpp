#include <jni.h>
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kNumLayers = 4;
constexpr int kMaxDecodeLen = 200;
constexpr int kVocabSize = 51866;
constexpr int32_t kTokenEot = 50257;

std::mutex g_state_mutex;
OrtEnv* g_env = nullptr;
bool g_qnn_registered = false;
bool g_qnn_found = false;
std::string g_last_error;

struct NpuSession {
    const OrtApi* api = nullptr;
    OrtSession* encoder = nullptr;
    OrtSession* decoder = nullptr;
    OrtMemoryInfo* mem_info = nullptr;
};

void set_error(const std::string& msg) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_last_error = msg;
}

bool check_status(const OrtApi* api, OrtStatus* status, const char* context) {
    if (!status) return true;
    const char* msg = api->GetErrorMessage(status);
    set_error(std::string(context) + ": " + (msg ? msg : "unknown ORT error"));
    api->ReleaseStatus(status);
    return false;
}

std::string to_string(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

void release_session(NpuSession* s) {
    if (!s) return;
    if (s->api) {
        if (s->decoder) s->api->ReleaseSession(s->decoder);
        if (s->encoder) s->api->ReleaseSession(s->encoder);
        if (s->mem_info) s->api->ReleaseMemoryInfo(s->mem_info);
    }
    delete s;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_lastError(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    return env->NewStringUTF(g_last_error.c_str());
}

JNIEXPORT jboolean JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_qnnFound(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    return g_qnn_found ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_open(
    JNIEnv* jenv, jclass,
    jstring j_qnn_ep_path,
    jstring j_qnn_htp_path,
    jstring j_encoder_onnx,
    jstring j_decoder_onnx) {
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) {
        set_error("OrtGetApiBase()->GetApi failed");
        return 0;
    }

    const std::string qnn_ep_path = to_string(jenv, j_qnn_ep_path);
    const std::string qnn_htp_path = to_string(jenv, j_qnn_htp_path);
    const std::string encoder_onnx = to_string(jenv, j_encoder_onnx);
    const std::string decoder_onnx = to_string(jenv, j_decoder_onnx);

    const OrtEpDevice* selected_device = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_last_error.clear();
        if (!g_env) {
            OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "HexNpuWhisper", &g_env);
            if (st) {
                const char* msg = api->GetErrorMessage(st);
                g_last_error = std::string("CreateEnv: ") + (msg ? msg : "unknown");
                api->ReleaseStatus(st);
                return 0;
            }
        }
        if (!g_qnn_registered) {
            OrtStatus* st = api->RegisterExecutionProviderLibrary(g_env, "QNNExecutionProvider", qnn_ep_path.c_str());
            if (st) {
                const char* msg = api->GetErrorMessage(st);
                g_last_error = std::string("RegisterExecutionProviderLibrary: ") + (msg ? msg : "unknown");
                api->ReleaseStatus(st);
                g_qnn_found = false;
                return 0;
            }
            g_qnn_registered = true;
        }

        const OrtEpDevice* const* devices = nullptr;
        size_t num_devices = 0;
        OrtStatus* st = api->GetEpDevices(g_env, &devices, &num_devices);
        if (st) {
            const char* msg = api->GetErrorMessage(st);
            g_last_error = std::string("GetEpDevices: ") + (msg ? msg : "unknown");
            api->ReleaseStatus(st);
            g_qnn_found = false;
            return 0;
        }
        for (size_t i = 0; i < num_devices; ++i) {
            const char* ep_name = api->EpDevice_EpName(devices[i]);
            if (ep_name && std::strcmp(ep_name, "QNNExecutionProvider") == 0) {
                const OrtHardwareDevice* hw = api->EpDevice_Device(devices[i]);
                if (hw && api->HardwareDevice_Type(hw) == OrtHardwareDeviceType_NPU) {
                    selected_device = devices[i];
                    break;
                }
                if (!selected_device) selected_device = devices[i];
            }
        }
        g_qnn_found = (selected_device != nullptr);
        if (!selected_device) {
            g_last_error = "QNNExecutionProvider reported no compatible NPU device";
            return 0;
        }
    }

    auto* session = new NpuSession();
    session->api = api;
    if (!check_status(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &session->mem_info),
                      "CreateCpuMemoryInfo")) {
        release_session(session);
        return 0;
    }

    OrtSessionOptions* opts = nullptr;
    if (!check_status(api, api->CreateSessionOptions(&opts), "CreateSessionOptions")) {
        release_session(session);
        return 0;
    }

    const char* keys[2] = {"backend_path", "htp_performance_mode"};
    const char* vals[2] = {qnn_htp_path.c_str(), "burst"};
    if (!check_status(api,
                      api->SessionOptionsAppendExecutionProvider_V2(
                          opts, g_env, &selected_device, 1, keys, vals, 2),
                      "AppendQnnEP")) {
        api->ReleaseSessionOptions(opts);
        release_session(session);
        return 0;
    }

    if (!check_status(api, api->CreateSession(g_env, encoder_onnx.c_str(), opts, &session->encoder),
                      "CreateEncoderSession")) {
        api->ReleaseSessionOptions(opts);
        release_session(session);
        return 0;
    }

    if (!check_status(api, api->CreateSession(g_env, decoder_onnx.c_str(), opts, &session->decoder),
                      "CreateDecoderSession")) {
        api->ReleaseSessionOptions(opts);
        release_session(session);
        return 0;
    }

    api->ReleaseSessionOptions(opts);
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT jintArray JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_decode(
    JNIEnv* jenv, jclass,
    jlong handle,
    jshortArray j_mel_u16,
    jintArray j_prompt) {
    auto* session = reinterpret_cast<NpuSession*>(handle);
    if (!session || !session->api || !session->encoder || !session->decoder || !j_mel_u16 || !j_prompt) {
        set_error("Invalid NPU session or inputs");
        return nullptr;
    }
    const OrtApi* api = session->api;

    jsize mel_len = jenv->GetArrayLength(j_mel_u16);
    if (mel_len != 128 * 3000) {
        set_error("Unexpected mel length");
        return nullptr;
    }
    std::vector<uint16_t> mel(static_cast<size_t>(mel_len));
    jenv->GetShortArrayRegion(j_mel_u16, 0, mel_len, reinterpret_cast<jshort*>(mel.data()));

    jsize prompt_len = jenv->GetArrayLength(j_prompt);
    if (prompt_len <= 0 || prompt_len >= kMaxDecodeLen) {
        set_error("Invalid prompt length");
        return nullptr;
    }
    std::vector<int32_t> tokens(static_cast<size_t>(prompt_len));
    jenv->GetIntArrayRegion(j_prompt, 0, prompt_len, tokens.data());

    // 1. Run encoder: input_features [1, 128, 3000] UINT16 -> 8 UINT8 cross KV tensors.
    const int64_t mel_shape[3] = {1, 128, 3000};
    OrtValue* mel_tensor = nullptr;
    if (!check_status(api,
                      api->CreateTensorWithDataAsOrtValue(
                          session->mem_info, mel.data(), mel.size() * sizeof(uint16_t),
                          mel_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, &mel_tensor),
                      "CreateMelTensor")) {
        return nullptr;
    }

    const char* enc_in_names[1] = {"input_features"};
    const char* enc_out_names[8] = {
        "k_cache_cross_0", "v_cache_cross_0",
        "k_cache_cross_1", "v_cache_cross_1",
        "k_cache_cross_2", "v_cache_cross_2",
        "k_cache_cross_3", "v_cache_cross_3",
    };
    OrtValue* enc_outs[8] = {nullptr};
    bool enc_ok = check_status(
        api,
        api->Run(session->encoder, nullptr, enc_in_names, &mel_tensor, 1, enc_out_names, 8, enc_outs),
        "RunEncoder");
    api->ReleaseValue(mel_tensor);
    if (!enc_ok) {
        for (OrtValue* v : enc_outs) if (v) api->ReleaseValue(v);
        return nullptr;
    }

    // 2. Run autoregressive decoder loop (up to 199 steps) on NPU.
    const char* dec_in_names[19] = {
        "input_ids",
        "attention_mask",
        "k_cache_self_0_in", "v_cache_self_0_in",
        "k_cache_self_1_in", "v_cache_self_1_in",
        "k_cache_self_2_in", "v_cache_self_2_in",
        "k_cache_self_3_in", "v_cache_self_3_in",
        "k_cache_cross_0", "v_cache_cross_0",
        "k_cache_cross_1", "v_cache_cross_1",
        "k_cache_cross_2", "v_cache_cross_2",
        "k_cache_cross_3", "v_cache_cross_3",
        "position_ids",
    };
    const char* dec_out_names[9] = {
        "logits",
        "k_cache_self_0_out", "v_cache_self_0_out",
        "k_cache_self_1_out", "v_cache_self_1_out",
        "k_cache_self_2_out", "v_cache_self_2_out",
        "k_cache_self_3_out", "v_cache_self_3_out",
    };

    constexpr size_t kSelfElems = 20 * 1 * 64 * (kMaxDecodeLen - 1);
    std::vector<uint8_t> init_k(kSelfElems, 128);
    std::vector<uint8_t> init_v(kSelfElems, 128);
    const int64_t k_self_shape[4] = {20, 1, 64, kMaxDecodeLen - 1};
    const int64_t v_self_shape[4] = {20, 1, kMaxDecodeLen - 1, 64};
    const int64_t id_shape[2] = {1, 1};
    const int64_t mask_shape[4] = {1, 1, 1, kMaxDecodeLen};
    const int64_t pos_shape[1] = {1};

    OrtValue* self_in[8] = {nullptr};
    bool ok = true;
    for (int i = 0; i < kNumLayers && ok; ++i) {
        ok = check_status(api,
                          api->CreateTensorWithDataAsOrtValue(
                              session->mem_info, init_k.data(), init_k.size(),
                              k_self_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &self_in[2 * i]),
                          "CreateInitK");
        if (ok) {
            ok = check_status(api,
                              api->CreateTensorWithDataAsOrtValue(
                                  session->mem_info, init_v.data(), init_v.size(),
                                  v_self_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &self_in[2 * i + 1]),
                              "CreateInitV");
        }
    }

    std::vector<uint16_t> mask(kMaxDecodeLen, 0);
    int32_t cur_id = 0;
    int32_t cur_pos = 0;
    OrtValue* id_tensor = nullptr;
    OrtValue* mask_tensor = nullptr;
    OrtValue* pos_tensor = nullptr;
    if (ok) {
        ok = check_status(api,
                          api->CreateTensorWithDataAsOrtValue(
                              session->mem_info, &cur_id, sizeof(cur_id),
                              id_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &id_tensor),
                          "CreateIdTensor") &&
             check_status(api,
                          api->CreateTensorWithDataAsOrtValue(
                              session->mem_info, mask.data(), mask.size() * sizeof(uint16_t),
                              mask_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, &mask_tensor),
                          "CreateMaskTensor") &&
             check_status(api,
                          api->CreateTensorWithDataAsOrtValue(
                              session->mem_info, &cur_pos, sizeof(cur_pos),
                              pos_shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &pos_tensor),
                          "CreatePosTensor");
    }

    int32_t last_token = -1;
    int repeat_count = 0;
    for (int step = 0; ok && step < kMaxDecodeLen - 1; ++step) {
        cur_id = tokens[static_cast<size_t>(step)];
        cur_pos = step;
        mask[static_cast<size_t>(kMaxDecodeLen - step - 1)] = 65535;

        const OrtValue* dec_ins[19] = {
            id_tensor,
            mask_tensor,
            self_in[0], self_in[1], self_in[2], self_in[3],
            self_in[4], self_in[5], self_in[6], self_in[7],
            enc_outs[0], enc_outs[1], enc_outs[2], enc_outs[3],
            enc_outs[4], enc_outs[5], enc_outs[6], enc_outs[7],
            pos_tensor,
        };
        OrtValue* dec_outs[9] = {nullptr};
        ok = check_status(
            api,
            api->Run(session->decoder, nullptr, dec_in_names, dec_ins, 19, dec_out_names, 9, dec_outs),
            "RunDecoder");
        if (!ok) {
            for (OrtValue* v : dec_outs) if (v) api->ReleaseValue(v);
            break;
        }

        uint16_t* logits = nullptr;
        ok = check_status(api, api->GetTensorMutableData(dec_outs[0], reinterpret_cast<void**>(&logits)),
                          "GetLogits");
        int32_t best_id = 0;
        if (ok && logits) {
            uint16_t best_val = logits[0];
            for (int i = 1; i < kVocabSize; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            }
        }
        api->ReleaseValue(dec_outs[0]);

        // Swap self KV cache tensors for next step, releasing previous ones.
        for (int i = 0; i < 8; ++i) {
            if (self_in[i]) api->ReleaseValue(self_in[i]);
            self_in[i] = dec_outs[1 + i];
        }
        if (!ok) break;

        if (step >= prompt_len - 1) {
            if (best_id == kTokenEot) break;
            if (best_id == last_token) {
                if (++repeat_count >= 12) break;
            } else {
                last_token = best_id;
                repeat_count = 0;
            }
            if (static_cast<int>(tokens.size()) < kMaxDecodeLen) {
                tokens.push_back(best_id);
            } else {
                break;
            }
        }
    }

    if (id_tensor) api->ReleaseValue(id_tensor);
    if (mask_tensor) api->ReleaseValue(mask_tensor);
    if (pos_tensor) api->ReleaseValue(pos_tensor);
    for (OrtValue* v : self_in) if (v) api->ReleaseValue(v);
    for (OrtValue* v : enc_outs) if (v) api->ReleaseValue(v);

    if (!ok) return nullptr;
    jintArray out = jenv->NewIntArray(static_cast<jsize>(tokens.size()));
    if (!out) return nullptr;
    jenv->SetIntArrayRegion(out, 0, static_cast<jsize>(tokens.size()), tokens.data());
    return out;
}

JNIEXPORT void JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_close(JNIEnv*, jclass, jlong handle) {
    release_session(reinterpret_cast<NpuSession*>(handle));
}

}  // extern "C"
