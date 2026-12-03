#!/usr/bin/env bash
# Owner-approved downloads for E4 and E7 (2026-12-03; TASK_spark_queue_E4_E7_R1 §3.2, §4.2), ~3.6 GB, pinned revisions.
# Files land in data/external/ (not in git); data/external/download_log.json records URL, revision, size and sha256.
#   scripts/download_e4_e7.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/external; mkdir -p "$D/e4/wic" "$D/e4/ud_ewt" "$D/e4/gap" "$D/e4/discovery" "$D/e7"
SG=3de24cf8022e94f4ee4b9d55a6f539891524d646          # aps/super_glue
DS=a2812b4a716bb4fb560a7af36bbf711bba8bbf61          # sileod/discovery (parquet conversion of this revision)
UD=491be069d36e378f67c29f183699eea88308ea42          # UniversalDependencies/UD_English-EWT
GAP=83135f26025cdd705c04f77e940d0c9201116b80         # google-research-datasets/gap-coreference
SC=3ba9d605774198c5868892d7a8deda78031a781f          # HuggingFaceTB/smollm-corpus (as in data/manifest.json)
LOG=$D/download_log.jsonl; : > "$LOG"
get() {  # url out license revision
  local url=$1 out=$2
  [[ -s $out ]] || curl -sSfL --retry 3 --max-time 3600 -o "$out.part" "$url" && { [[ -s $out ]] || mv "$out.part" "$out"; }
  local sha size
  sha=$(sha256sum "$out" | cut -d' ' -f1); size=$(stat -c %s "$out")
  printf '{"file": "%s", "url": "%s", "license": "%s", "revision": "%s", "size": %s, "sha256": "%s"}\n' \
    "$out" "$url" "$3" "$4" "$size" "$sha" >> "$LOG"
  echo "ok $out ($size bytes)"
}
for s in train validation test; do
  get "https://huggingface.co/datasets/aps/super_glue/resolve/$SG/wic/$s-00000-of-00001.parquet" "$D/e4/wic/$s.parquet" "CC BY-NC 4.0 (WiC)" "$SG"
done
for s in train dev test; do
  get "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/$UD/en_ewt-ud-$s.conllu" "$D/e4/ud_ewt/en_ewt-ud-$s.conllu" "CC BY-SA 4.0" "$UD"
done
get "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/$UD/LICENSE.txt" "$D/e4/ud_ewt/LICENSE.txt" "CC BY-SA 4.0" "$UD"
for s in development validation test; do
  get "https://raw.githubusercontent.com/google-research-datasets/gap-coreference/$GAP/gap-$s.tsv" "$D/e4/gap/gap-$s.tsv" "Apache-2.0" "$GAP"
done
for s in validation test; do
  get "https://huggingface.co/datasets/sileod/discovery/resolve/refs%2Fconvert%2Fparquet/default/$s/0000.parquet" "$D/e4/discovery/$s.parquet" "Apache-2.0" "$DS (refs/convert/parquet)" \
    || get "https://huggingface.co/api/datasets/sileod/discovery/parquet/default/$s/0.parquet" "$D/e4/discovery/$s.parquet" "Apache-2.0" "$DS (parquet API)"
done
get "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/$SC/fineweb-edu-dedup/train-00000-of-00234.parquet" "$D/e7/fineweb-edu-dedup_train-00000-of-00234.parquet" "ODC-By" "$SC"
get "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/$SC/cosmopedia-v2/train-00000-of-00104.parquet" "$D/e7/cosmopedia-v2_train-00000-of-00104.parquet" "ODC-By" "$SC"
echo "all downloads done"
