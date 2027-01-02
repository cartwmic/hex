#include <jni.h>
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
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
// The last transcription in numbers, never its tokens: what each step took and whether the encoder gave a real signal.
std::string g_last_run;

// What ONNX Runtime and the QNN plugin log while a session opens. When the plugin's backend setup fails, ONNX
// Runtime only logs the reason and reports a general "EPContext node ... not compatible" error, so the log is the
// one place the cause appears. Its own lock: the logger runs inside calls made under g_state_mutex.
std::mutex g_log_mutex;
std::vector<std::string> g_log;
constexpr size_t kMaxLogLines = 80;

void ORT_API_CALL keep_log(void*, OrtLoggingLevel severity, const char*, const char*, const char* where,
                           const char* message) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_log.size() >= kMaxLogLines) return;
    std::string place(where ? where : "");
    const size_t slash = place.find_last_of('/');
    if (slash != std::string::npos) place.erase(0, slash + 1);
    g_log.push_back(std::string(severity >= ORT_LOGGING_LEVEL_ERROR ? "E " : "W ") + place + ": " +
                    (message ? message : ""));
}

// Messages can hold bytes NewStringUTF aborts on.
jstring to_jstring(JNIEnv* env, std::string text) {
    for (char& c : text) if (static_cast<unsigned char>(c) >= 0x80 || c == '\0') c = '?';
    return env->NewStringUTF(text.c_str());
}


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

std::vector<std::string> to_strings(JNIEnv* env, jobjectArray array) {
    std::vector<std::string> out;
    const jsize n = array ? env->GetArrayLength(array) : 0;
    for (jsize i = 0; i < n; ++i) {
        auto s = static_cast<jstring>(env->GetObjectArrayElement(array, i));
        out.push_back(to_string(env, s));
        env->DeleteLocalRef(s);
    }
    return out;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// An encoder output in numbers: its range and mean as stored (128 is zero), and the shares that are zero or cut off at
// either end. A dead chip result is all one value; a wrongly scaled one is mostly cut off.
std::string tensor_numbers(const OrtApi* api, const char* name, OrtValue* value) {
    uint8_t* data = nullptr;
    OrtTensorTypeAndShapeInfo* info = nullptr;
    size_t count = 0;
    if (OrtStatus* st = api->GetTensorMutableData(value, reinterpret_cast<void**>(&data))) { api->ReleaseStatus(st); return {}; }
    if (OrtStatus* st = api->GetTensorTypeAndShape(value, &info)) { api->ReleaseStatus(st); return {}; }
    if (OrtStatus* st = api->GetTensorShapeElementCount(info, &count)) { api->ReleaseStatus(st); count = 0; }
    api->ReleaseTensorTypeAndShapeInfo(info);
    if (!data || !count) return {};
    size_t bins[256] = {0};
    for (size_t i = 0; i < count; ++i) ++bins[data[i]];
    int low = 0, high = 255;
    while (!bins[low]) ++low;
    while (!bins[high]) --high;
    double sum = 0;
    for (int i = 0; i < 256; ++i) sum += static_cast<double>(i) * bins[i];
    char line[160];
    std::snprintf(line, sizeof line, "\n%s: %d to %d, mean %.1f, zero %.1f%%, cut off %.1f%%", name, low, high, sum / count,
                  100.0 * bins[128] / count, 100.0 * (bins[0] + bins[255]) / count);
    return line;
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
    return to_jstring(env, g_last_error);
}

// The last transcription in numbers.
JNIEXPORT jstring JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_lastRun(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    return to_jstring(env, g_last_run);
}

// The log lines kept since the last call, one per line.
JNIEXPORT jstring JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_takeLog(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::string all;
    for (const auto& line : g_log) { if (!all.empty()) all += '\n'; all += line; }
    g_log.clear();
    return to_jstring(env, all);
}

JNIEXPORT jstring JNICALL
Java_ly_anoma_hex_speech_NpuWhisperNative_runtimeVersion(JNIEnv* env, jclass) {
    return to_jstring(env, OrtGetApiBase()->GetVersionString());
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
    jstring j_encoder_onnx,
    jstring j_decoder_onnx,
    jobjectArray j_keys,
    jobjectArray j_values) {
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) {
        set_error("OrtGetApiBase()->GetApi failed");
        return 0;
    }

    const std::string qnn_ep_path = to_string(jenv, j_qnn_ep_path);
    const std::string encoder_onnx = to_string(jenv, j_encoder_onnx);
    const std::string decoder_onnx = to_string(jenv, j_decoder_onnx);
    const std::vector<std::string> keys = to_strings(jenv, j_keys);
    const std::vector<std::string> vals = to_strings(jenv, j_values);
    if (keys.size() != vals.size()) {
        set_error("Option names and values differ in number");
        return 0;
    }

    const OrtEpDevice* selected_device = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_last_error.clear();
        if (!g_env) {
            OrtStatus* st = api->CreateEnvWithCustomLogger(
                keep_log, nullptr, ORT_LOGGING_LEVEL_WARNING, "HexNpuWhisper", &g_env);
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

    std::vector<const char*> key_ptrs, val_ptrs;
    for (const auto& k : keys) key_ptrs.push_back(k.c_str());
    for (const auto& v : vals) val_ptrs.push_back(v.c_str());
    if (!check_status(api,
                      api->SessionOptionsAppendExecutionProvider_V2(
                          opts, g_env, &selected_device, 1, key_ptrs.data(), val_ptrs.data(), key_ptrs.size()),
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
    jintArray j_prompt,
    jboolean numbers) {
    { std::lock_guard<std::mutex> lock(g_state_mutex); g_last_run.clear(); }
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
    const auto encoder_start = std::chrono::steady_clock::now();
    bool enc_ok = check_status(
        api,
        api->Run(session->encoder, nullptr, enc_in_names, &mel_tensor, 1, enc_out_names, 8, enc_outs),
        "RunEncoder");
    const double encoder_ms = ms_since(encoder_start);
    std::string tensors;
    if (enc_ok && numbers) for (int i = 0; i < 8; ++i) tensors += tensor_numbers(api, enc_out_names[i], enc_outs[i]);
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

    const auto decoder_start = std::chrono::steady_clock::now();
    int steps = 0;
    double first_ms = 0;
    const char* ended = "at the length limit";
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
        if (++steps == 1) first_ms = ms_since(decoder_start);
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
            if (best_id == kTokenEot) { ended = "with the end token"; break; }
            if (best_id == last_token) {
                if (++repeat_count >= 12) { ended = "repeating one token"; break; }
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

    {
        char line[256];
        std::snprintf(line, sizeof line, "encoder %.0f ms, decoder %d steps in %.0f ms (first %.0f ms), %d new tokens, ended %s",
                      encoder_ms, steps, ms_since(decoder_start), first_ms, static_cast<int>(tokens.size()) - prompt_len,
                      ok ? ended : "with an error");
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_last_run = line + tensors;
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
