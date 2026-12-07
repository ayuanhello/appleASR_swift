#!/usr/bin/env bash
# Find the exact QNN context that reproduces the runtime's first-pass RNN
# weights for the 0039 winner path (evidence: traces/rnntrace-0039.jsonl).
set -u
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
root=/Users/a0000/test/1106/zh-cn-offline-asr
probe() {
  xcrun simctl spawn booted $root/bin/QNNLMProbe-sim \
    --asset-data $root/models/EmbeddedSpeech-zh_CN/assistant.zh_CN/AssetData \
    --coreml-models $root/models/CoreML-zh_CN/compiled \
    --context "$1" --word "#$2" --context-size "$3" 2>/dev/null \
    | tail -1 | grep -o 'logp=-\?[0-9.]*'
}
# winner path: word -> (id, runtime weight)
declare -a IDS=(7665 6942 5687 6891 622 4218 41 2039 21179 31606 5169 461)
declare -a RT=(11.125 11.867188 9.492188 8.421875 5.527344 4.937500 \
  1.726562 7.636719 10.187500 7.195312 4.582031 4.687500)
hist="2"
for i in "${!IDS[@]}"; do
  wid=${IDS[$i]}; rt=${RT[$i]}
  word=$((i + 1))
  # candidates: all suffixes of the history BEFORE this word, with and
  # without BOS
  IFS=',' read -ra H <<< "$hist"
  n=${#H[@]}
  found=""
  for start in $(seq 0 $((n - 1))); do
    suf=$(IFS=,; echo "${H[*]:start}")
    for c in "$suf" "${suf#2,}"; do
      [[ -z "$c" || "$c" == "2" ]] && continue
      sz=$(awk -F, '{print NF}' <<< "$c")
      w=$(probe "$c" "$wid" "$sz")
      w=${w#logp=}
      if [[ -n "$w" ]]; then
        d=$(python3 -c "print(abs(abs($w)-$rt))")
        if python3 -c "exit(0 if $d < 1e-6 else 1)"; then
          found="$c -> $w (len $sz)"
          break 2
        fi
      fi
    done
  done
  if [[ -z "$found" ]]; then
    echo "word $word id=$wid rt=$rt : NO MATCH"
  else
    echo "word $word id=$wid rt=$rt : ctx=[$found]"
  fi
  hist="$hist,${IDS[$i]}"
done
