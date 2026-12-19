#!/usr/bin/env python3
"""Generates src/main/java/org/measly/litert/ffi from LiteRT's C headers with jextract.

    tools/generate_bindings.py            regenerate for the version in litert-binaries.properties
    tools/generate_bindings.py --check    only report whether the committed files match (exit 1 if not)

Uses the headers from LiteRT's public source archive and a jextract build pinned by SHA-256.
Downloads are kept in build/bindgen.
"""
import difflib, hashlib, pathlib, platform, re, shutil, subprocess, sys, tarfile, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT / "build/bindgen"
TARGET = ROOT / "src/main/java/org/measly/litert/ffi"

JEXTRACT = "https://download.java.net/java/early_access/jextract/25/2/openjdk-25-jextract+2-4_{}_bin.tar.gz"
JEXTRACT_SHA256 = {
    "macos-aarch64": "3dd1dd1bde059d271739e2cc2290c64f93f85488c86c01e566c0e374eece798f",
    "linux-x64": "d0cc481abc1adb16fb9514e1c5e0bfc08d38c29228bece667fb5054ceaffaa42",
}

HEADERS = ["common", "environment", "model", "options", "opaque_options", "compiled_model",
           "tensor_buffer", "tensor_buffer_requirements"]
FUNCTIONS = """
LiteRtCreateEnvironment
LiteRtCreateModelFromFile LiteRtDestroyModel
LiteRtGetNumModelSignatures LiteRtGetModelSignature LiteRtGetSignatureKey
LiteRtGetNumSignatureInputs LiteRtGetSignatureInputName LiteRtGetSignatureInputTensorByIndex
LiteRtGetNumSignatureOutputs LiteRtGetSignatureOutputName LiteRtGetSignatureOutputTensorByIndex
LiteRtGetTensorTypeId LiteRtGetRankedTensorType
LiteRtGetQuantizationTypeId LiteRtGetPerTensorQuantization
LiteRtCreateOptions LiteRtDestroyOptions LiteRtSetOptionsHardwareAccelerators
LiteRtCreateOpaqueOptions LiteRtDestroyOpaqueOptions LiteRtAddOpaqueOptions
LiteRtCreateCompiledModel LiteRtDestroyCompiledModel LiteRtRunCompiledModel
LiteRtGetCompiledModelInputBufferRequirements LiteRtGetCompiledModelOutputBufferRequirements
LiteRtCreateManagedTensorBufferFromRequirements LiteRtDestroyTensorBuffer
LiteRtGetTensorBufferSize LiteRtLockTensorBuffer LiteRtUnlockTensorBuffer
""".split()
TYPEDEFS = ["LiteRtLayout", "LiteRtRankedTensorType", "LiteRtQuantizationPerTensor"]
CONSTANTS = ["kLiteRtStatusOk", "kLiteRtHwAcceleratorCpu", "kLiteRtTensorBufferLockModeRead",
             "kLiteRtTensorBufferLockModeWrite", "kLiteRtRankedTensorType",
             "kLiteRtQuantizationPerTensor", "LITERT_TENSOR_MAX_RANK"] + [
    "kLiteRtElementType" + t for t in
    ("Float32", "Int32", "UInt8", "Int64", "Bool", "Int16", "Int8", "Float16", "Float64")]

# CompiledModel passes the thread count as text that LiteRT parses. No header describes the format,
# so at least make sure the identifier and key still appear in LiteRT's source.
PAYLOAD_STRINGS = ['"xnnpack"', '"num_threads"']
PAYLOAD_SOURCES = r"litert/(c/options|runtime)/litert_cpu_options\.cc"


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(path)
    return path


def jextract():
    key = {("Darwin", "arm64"): "macos-aarch64", ("Linux", "x86_64"): "linux-x64"}.get(
        (platform.system(), platform.machine()))
    if key is None:
        sys.exit("Run this on macOS arm64 or Linux x86_64.")
    archive = download(JEXTRACT.format(key), WORK / f"jextract-{key}.tar.gz")
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != JEXTRACT_SHA256[key]:
        archive.unlink()
        sys.exit(f"jextract SHA-256 mismatch: expected {JEXTRACT_SHA256[key]}, got {actual}")
    home = WORK / f"jextract-{key}"
    if not home.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(home, filter="data")
    return next(home.glob("*/bin/jextract"))


def headers(version):
    """Extracts litert/c/**/*.h and checks the undocumented option text. Returns the include root."""
    archive = download(f"https://github.com/google-ai-edge/LiteRT/archive/refs/tags/v{version}.tar.gz",
                       WORK / f"litert-{version}.tar.gz")
    include = WORK / f"include-{version}"
    shutil.rmtree(include, ignore_errors=True)
    options = ""
    with tarfile.open(archive) as tar:
        for member in tar:
            path = member.name.split("/", 1)[-1]
            if not member.isfile():
                continue
            if re.fullmatch(r"litert/c/[\w/]+\.h", path):
                (include / path).parent.mkdir(parents=True, exist_ok=True)
                (include / path).write_bytes(tar.extractfile(member).read())
            elif re.fullmatch(PAYLOAD_SOURCES, path):
                options += tar.extractfile(member).read().decode()
    missing = [s for s in PAYLOAD_STRINGS if s not in options]
    if missing:
        sys.exit(f"{missing} not found in LiteRT {version}'s CPU options source: check CompiledModel.compile")
    # Written by Google's build with compile-time feature switches; the C API does not need them.
    stub = include / "litert/build_common/build_config.h"
    stub.parent.mkdir(parents=True, exist_ok=True)
    stub.write_text("")
    return include


def generate(version):
    tool, include = jextract(), headers(version)
    out = WORK / "out"
    shutil.rmtree(out, ignore_errors=True)
    umbrella = WORK / "litert.h"
    umbrella.write_text("".join(f'#include "litert/c/litert_{h}.h"\n' for h in HEADERS))
    args = [str(tool), "-I", str(include), "-t", "org.measly.litert.ffi",
            "--header-class-name", "LiteRt", "--output", str(out)]
    for flag, names in (("function", FUNCTIONS), ("typedef", TYPEDEFS), ("constant", CONSTANTS)):
        for name in names:
            args += [f"--include-{flag}", name]
    # jextract warns that it skips LiteRtLayout's bitfields; CompiledModel reads the rank by hand.
    subprocess.run(args + [str(umbrella)], check=True)
    files = {}
    for path in (out / "org/measly/litert/ffi").glob("*.java"):
        # size_t is "long" here but C's long is 32-bit on Windows, where jextract's C_LONG constant
        # would fail to initialize. long long is 64-bit on every platform this engine supports.
        text = re.sub(r"\n.*OfLong C_LONG = [^\n]*", "", path.read_text())
        text = re.sub(r"\bC_LONG\b", "C_LONG_LONG", text)
        # Anonymous structs are named after their line number, which is noise in a version diff.
        text = re.sub(r"\$anon\$\d+:\d+", "$anon", text)
        files[path.name] = re.sub(r"[ \t]+$", "", text, flags=re.M)
    everything = "".join(files.values())
    missing = [n for n in FUNCTIONS + CONSTANTS if not re.search(rf"\b{n}\(", everything)]
    missing += [t for t in TYPEDEFS if t + ".java" not in files]
    if missing:
        sys.exit(f"Not declared in LiteRT {version}: {', '.join(missing)}")
    return files


def main():
    if sys.argv[1:] not in ([], ["--check"]):
        sys.exit(__doc__)
    version = re.search(r"^version=(\S+)", (ROOT / "litert-binaries.properties").read_text(), re.M)[1]
    new = generate(version)
    old = {p.name: p.read_text() for p in TARGET.glob("*.java")}
    changed = sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n))
    if sys.argv[1:]:
        for n in changed:
            sys.stdout.writelines(difflib.unified_diff(
                old.get(n, "").splitlines(True), new.get(n, "").splitlines(True), f"committed/{n}", f"generated/{n}"))
    else:
        TARGET.mkdir(parents=True, exist_ok=True)
        for n in old.keys() - new.keys():
            (TARGET / n).unlink()
        for n, text in new.items():
            (TARGET / n).write_text(text)
    print(f"LiteRT {version}: {len(FUNCTIONS)} functions, {len(changed)} of {len(new)} files differ"
          + ("" if sys.argv[1:] or not changed else ", now updated"))
    sys.exit(bool(sys.argv[1:] and changed))


if __name__ == "__main__":
    main()
