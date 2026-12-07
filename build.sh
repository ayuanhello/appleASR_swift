#!/bin/bash
# Build all binaries for the zh_CN offline dictation Swift port.
#
# Primary targets:
#   bin/AppleASR        macOS native recognizer (CoreML acoustic backend).
#   bin/AppleASR-sim    iOS-simulator build of the recognizer; the 200-sample
#                       gate runs this with `--am bnns`.
#   bin/SimulatorOracle in-simulator real Apple Speech oracle (SpeechAnalyzer),
#                       used to generate the reference traces.
#   Probe tools (Swift): FSTProbe, FSTClosureProbe, QNNLMProbe, BNNSQNNProbe,
#                       TLGSymbolProbe, MILEvaluatorProbe, ArcDump, CompareTrace,
#                       CoreMLProbe, PunctuationProbe, PunctuationDump,
#                       SpeechPunctuationOracle, etc.
#
# Each swiftc invocation below lists its exact source set (that list is the
# real dependency graph for that product).  DEVELOPER_DIR is set to a full
# Xcode so xcrun resolves the macOS / iPhoneSimulator SDKs.
set -euo pipefail

package_root="$(cd "$(dirname "$0")" && pwd)"
# Build outputs go here; create it since bin/ is gitignored and absent on a
# fresh clone.
mkdir -p "$package_root/bin"
xcode_developer="/Applications/Xcode.app/Contents/Developer"

if [[ ! -d "$xcode_developer" ]]; then
    echo "Xcode not found at $xcode_developer" >&2
    exit 1
fi

export DEVELOPER_DIR="$xcode_developer"

xcrun --sdk macosx swiftc \
    -O \
    "$package_root/src/CoreMLProbe.swift" \
    -o "$package_root/bin/CoreMLProbe"

xcrun --sdk macosx swiftc \
    -O \
    "$package_root/src/PunctuationProbe.swift" \
    -o "$package_root/bin/PunctuationProbe"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    "$package_root/src/CoreMLGraphRunner.swift" \
    -o "$package_root/bin/CoreMLGraphRunner"

xcrun --sdk macosx swiftc \
    -O -whole-module-optimization \
    -parse-as-library \
    -import-objc-header "$package_root/src/kaldi_fbank.h" \
    -lc++ \
    -Xcc -DACCELERATE_NEW_LAPACK \
    "$package_root/src/AppleFST.swift" \
    "$package_root/src/ApplePhoneDet.swift" \
    "$package_root/src/AppleRealign.swift" \
    "$package_root/src/AppleQNNLM.swift" \
    "$package_root/src/AppleAssetConfig.swift" \
    "$package_root/src/AppleITN.swift" \
    "$package_root/src/MILEvaluator.swift" \
    "$package_root/src/AppleTantorAssets.swift" \
    "$package_root/src/AppleTantor.swift" \
    "$package_root/src/BNNSQNN.swift" \
    "$package_root/src/BNNSAM.swift" \
    "$package_root/src/KaldiFbank.swift" \
    "$package_root/src/qnn_options_shim.c" \
    "$package_root/src/kaldi_fbank.c" \
    "$package_root/src/kaldi_srfft.cc" \
    "$package_root/src/AppleASR.swift" \
    -o "$package_root/bin/AppleASR"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    -import-objc-header "$package_root/src/kaldi_fbank.h" \
    "$package_root/src/AppleFST.swift" \
    "$package_root/src/ApplePhoneDet.swift" \
    "$package_root/src/AppleRealign.swift" \
    "$package_root/src/AppleQNNLM.swift" \
    "$package_root/src/BNNSQNN.swift" \
    "$package_root/src/AppleAssetConfig.swift" \
    "$package_root/src/qnn_options_shim.c" \
    "$package_root/tools/FSTProbe.swift" \
    -o "$package_root/bin/FSTProbe"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    -import-objc-header "$package_root/src/kaldi_fbank.h" \
    "$package_root/src/AppleFST.swift" \
    "$package_root/src/ApplePhoneDet.swift" \
    "$package_root/src/AppleRealign.swift" \
    "$package_root/src/AppleQNNLM.swift" \
    "$package_root/src/BNNSQNN.swift" \
    "$package_root/src/AppleAssetConfig.swift" \
    "$package_root/src/qnn_options_shim.c" \
    "$package_root/tools/FSTClosureProbe.swift" \
    -o "$package_root/bin/FSTClosureProbe"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    -import-objc-header "$package_root/src/kaldi_fbank.h" \
    "$package_root/src/AppleQNNLM.swift" \
    "$package_root/src/BNNSQNN.swift" \
    "$package_root/src/qnn_options_shim.c" \
    "$package_root/tools/QNNLMProbe.swift" \
    -o "$package_root/bin/QNNLMProbe"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    -import-objc-header "$package_root/src/kaldi_fbank.h" \
    "$package_root/src/AppleQNNLM.swift" \
    "$package_root/src/BNNSQNN.swift" \
    "$package_root/src/AppleAssetConfig.swift" \
    "$package_root/src/AppleFST.swift" \
    "$package_root/src/ApplePhoneDet.swift" \
    "$package_root/src/AppleRealign.swift" \
    "$package_root/src/qnn_options_shim.c" \
    "$package_root/tools/TLGSymbolProbe.swift" \
    -o "$package_root/bin/TLGSymbolProbe"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    "$package_root/tools/CompareTrace.swift" \
    -o "$package_root/bin/CompareTrace"

xcrun --sdk macosx swiftc \
    -O \
    -parse-as-library \
    "$package_root/src/MILEvaluator.swift" \
    "$package_root/tools/MILEvaluatorProbe.swift" \
    -o "$package_root/bin/MILEvaluatorProbe"

xcrun --sdk iphonesimulator swiftc \
    -O \
    -parse-as-library \
    -target arm64-apple-ios26.2-simulator \
    "$package_root/tools/SimulatorOracle.swift" \
    -o "$package_root/bin/SimulatorOracle"

# The in-simulator build of the recognizer used by the 200-sample gate.
# Keeping it in sync with the macOS build prevents stale-binary results.
xcrun --sdk iphonesimulator swiftc \
    -O -whole-module-optimization \
    -parse-as-library \
    -target arm64-apple-ios26.2-simulator \
    -import-objc-header "$package_root/src/kaldi_fbank.h" \
    -lc++ \
    -Xcc -DACCELERATE_NEW_LAPACK \
    "$package_root/src/AppleFST.swift" \
    "$package_root/src/ApplePhoneDet.swift" \
    "$package_root/src/AppleQNNLM.swift" \
    "$package_root/src/AppleAssetConfig.swift" \
    "$package_root/src/AppleRealign.swift" \
    "$package_root/src/AppleITN.swift" \
    "$package_root/src/MILEvaluator.swift" \
    "$package_root/src/AppleTantorAssets.swift" \
    "$package_root/src/AppleTantor.swift" \
    "$package_root/src/BNNSQNN.swift" \
    "$package_root/src/BNNSAM.swift" \
    "$package_root/src/KaldiFbank.swift" \
    "$package_root/src/qnn_options_shim.c" \
    "$package_root/src/kaldi_fbank.c" \
    "$package_root/src/kaldi_srfft.cc" \
    "$package_root/src/AppleASR.swift" \
    -o "$package_root/bin/AppleASR-sim"

echo "Built programs in $package_root/bin"
