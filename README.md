# LiteRT engine for DJL (prototype)

Runs `.tflite` models in [DJL](https://djl.ai/) on the CPU, using Google's
[LiteRT](https://github.com/google-ai-edge/LiteRT) runtime. This is a prototype with no released artifacts yet.

The engine contains no native code of its own. It is Java, plus Google's prebuilt library, pinned by
SHA-256 in [`litert-binaries.properties`](litert-binaries.properties) and called through Java's Foreign Function & Memory
API. It needs Java 25 or later.

| Package | Contents |
|---|---|
| `org.measly.litert.engine` | The DJL engine |
| `org.measly.litert.runtime` | Handwritten wrappers; the only code that calls LiteRT |
| `org.measly.litert.ffi` | Generated from LiteRT's C headers by `jextract`; do not edit |

## Use

```java
Criteria<NDList, NDList> criteria =
        Criteria.builder()
                .setTypes(NDList.class, NDList.class)
                .optEngine("LiteRT")
                .optModelPath(Path.of("models"))
                .optModelName("mobilenet_v2") // models/mobilenet_v2.tflite
                .optOption("numThreads", "8")
                .optTranslator(new NoopTranslator(null))
                .build();
```

| Option | Meaning | Default |
|---|---|---|
| `numThreads` | CPU threads for this model | 1, LiteRT's own default |
| `signature` | Which signature to run | The first in the file |

Set `LITERT_LIBRARY_PATH` to use a different LiteRT library.

## Build

```bash
./gradlew build nativeJars
```

This needs JDK 25. `build/libs` gets one pure-Java jar and one jar per platform holding only Google's library and its
license notices.
An application needs the Java jar and the jar for its platform.

To also test real models, pass a folder containing `<name>.tflite`, `<name>.in.bin` and `<name>.ref.bin`
(little-endian float32, input shape 1×3×224×224). It times the models, so run it on an idle machine:

```bash
./gradlew test --tests '*BigModelTest' -PbigModels=/path/to/folder
```

## Bump LiteRT

1. Update the version, all four library hashes, and the URL and hash for the notices in `litert-binaries.properties`.
2. Run `tools/generate_bindings.py` and review the diff in `ffi`. No diff means none of the declarations this engine uses
   changed. Most signature changes, such as the one LiteRT 2.1.6 made to `LiteRtCreateModelFromFile`, then fail to compile.
   Read any diff anyway: two swapped arguments of the same type would still compile.
3. Update the version expected by `engineIsRegistered`, and open a pull request. CI runs the unit tests on every platform.
4. Run `BigModelTest` yourself (see Build). CI has no large models, and no other test checks `numThreads`.
5. If the build reports a component without a notice, add it (see Licenses).

`tools/generate_bindings.py --check` confirms that the committed bindings match Google's headers. It needs Python 3.12 or
later, and runs on macOS arm64 and Linux x86_64.

## Licenses

This engine is under the Apache License 2.0. Each platform jar has the license and third-party notices for Google's library
in `META-INF/licenses/litert`. Google publishes none next to its desktop libraries, so the build takes them from Google's
Android package of the same LiteRT version, pinned by SHA-256.

Google's file covers far more than this library contains, including a copy of the GPL, so license scanners may flag the jars.
It also lacks two components that are in the library, FarmHash and libunwind. Their licenses are in [`notices`](notices).

[`notices/components.properties`](notices/components.properties) lists every component identified so far and where its notice
is. The build fails if one of those notices is missing, or if a library contains a `third_party` source path that is not
listed. It cannot detect a new component that leaves no such path, as XNNPACK and Eigen do not.

## Limits

- Java prints a native-access warning unless the application runs with `--enable-native-access=ALL-UNNAMED`.
- CPU only. Inputs must match the model's shapes and types exactly; dynamic shapes are rejected at load.
- Calls to one loaded model run one at a time. Load the model again to run in parallel.
- Quantized models take and return raw integers. `LrtSymbolBlock.getInputInfo()` has the scale and zero point.
- `NDArray` only holds data: there is no arithmetic, so the default stacking batchifier does not work.
- LiteRT writes its own log lines to stderr, and the shipped library has no exported way to quiet them.
- `numThreads` relies on an undocumented text format, because LiteRT does not export its CPU option setters.
  LiteRT ignores keys it does not know, so if the format changed the option would silently stop working.
  Only `BigModelTest` would notice; `generate_bindings.py` checks that the key names are still in LiteRT's source.
- `jextract` cannot generate bitfields, so `CompiledModel` reads a tensor's rank by hand.

## Checked so far

CI runs the unit tests on Linux x86_64 and aarch64, macOS arm64 and Windows x86_64. Real models have only been run on macOS
arm64 and Linux x86_64.

Tested on macOS arm64 and Linux x86_64 on 2026-12-18 with LiteRT 2.5.0. On a Ryzen 7 5800XT, MobileNetV2 and ResNet50
(fp32 and int8) and ViT-B/16 (fp32) gave byte-identical outputs to Google's Python API. Median latency was within 6% of it
either way, at 1 and 8 threads.

An earlier version of this engine used JNA. On the same machine and JDK 25, the two versions' medians were within 1% of each
other on those models. With a tiny one-convolution model, a whole DJL prediction took 1.8 µs instead of 4.4 µs. Part of that
comes from making two fewer native calls per prediction.

## Before a release

- No real model has been run on Windows x86_64 or Linux aarch64.
- Google publishes no build attestation for these binaries. The hashes prove which file was shipped, not how it was built.
- The list of third-party components was worked out from the binaries and LiteRT's source, not confirmed by Google.
- There is no publishing setup.
