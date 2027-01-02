# Everything around the AI chip on an x86-64 Linux machine: builds the chip's network for the processor, the app's own
# native code against the same ONNX Runtime, and runs ChipPathTest. From the repository's root, with the Android SDK in
# ANDROID_HOME and about 25 GB of memory. "prepare" makes the model and libraries, "test" runs the test, no word does both.
set -eu
here="$PWD/android/benchmark/ai-chip"; export CHIP_TEST_DIR="${CHIP_TEST_DIR:-$PWD/.chip}"; mkdir -p "$CHIP_TEST_DIR/lib"
if [ "${1:-both}" != test ]; then
python3 -m pip install -q uv --target "$PWD/.uv" 2>/dev/null; uv="$PWD/.uv/bin/uv"; export UV_PYTHON_INSTALL_DIR="$PWD/.pythons"
"$uv" venv -q -p 3.12 .chipenv
"$uv" pip install -q -p .chipenv --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
"$uv" pip install -q -p .chipenv transformers==4.51.3 onnx==1.18.0 numpy onnxruntime==1.30.0 onnxruntime-qnn==2.7.0
export HF_HOME="$PWD/.hf"
(cd "$here" && "$OLDPWD/.chipenv/bin/python" standin.py "$CHIP_TEST_DIR")
rm -r "$HF_HOME"
site=$(echo .chipenv/lib/python3.12/site-packages)
curl -fsSL https://raw.githubusercontent.com/openai/whisper/839639a223b92ad61851baae9ad8a695ccb41ce5/whisper/assets/multilingual.tiktoken -o "$CHIP_TEST_DIR/multilingual.tiktoken"
cp "$site/onnxruntime_qnn/libonnxruntime_providers_qnn.so" "$CHIP_TEST_DIR/lib/"
# No chip here: the plugin finds this is no library and leaves the network to the processor.
echo "not a library" > "$CHIP_TEST_DIR/lib/libQnnHtp.so"
ort=$(ls "$site"/onnxruntime/capi/libonnxruntime.so.1.30.0); cp "$ort" "$CHIP_TEST_DIR/lib/libonnxruntime.so.1"
ln -sf libonnxruntime.so.1 "$CHIP_TEST_DIR/lib/libonnxruntime.so"
mkdir -p .ortaar; curl -fsSL https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.30.0/onnxruntime-android-1.30.0.aar -o .ortaar/o.zip
unzip -qo .ortaar/o.zip 'headers/*' -d .ortaar
java=$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")
g++ -std=c++17 -O2 -fPIC -shared -I"$java/include" -I"$java/include/linux" -I.ortaar/headers android/app/src/main/cpp/hexnpu.cpp \
  -o "$CHIP_TEST_DIR/lib/libhexnpu.so" -L"$CHIP_TEST_DIR/lib" -lonnxruntime -Wl,-rpath,"$CHIP_TEST_DIR/lib"
fi
[ "${1:-both}" != prepare ] || exit 0
export LD_LIBRARY_PATH="$CHIP_TEST_DIR/lib"
cd android && ./gradlew --no-daemon --max-workers 4 :app:testDebugUnitTest --tests '*ChipPathTest*' --tests '*NpuWhisper*' -i 2>&1 | grep -vE "^(Caching|Build cache|file or dir|Skipping|Resolve|Task ':|Selected|:app|Stored|$)" | tail -150
exit "${PIPESTATUS[0]}"
