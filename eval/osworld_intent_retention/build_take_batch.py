from __future__ import annotations

import argparse
import json
from pathlib import Path



from rubric_to_voice.canonical import file_hash, load_json, write_canonical


REVISION = "93e7056b503d3bfd2124ebf0953cd93ac79287eb"
BASE_CONFIGURATIONS = (
    ("gpt4o_raw", "GPT-4o Transcribe raw ASR", "gpt-4o-transcribe", "raw_asr.jsonl", "raw_asr", False),
    ("gpt4o_ontology", "GPT-4o Transcribe typeless ontology fix", "gpt-4o-transcribe", "typeless_ontology_fix.jsonl", "typeless_ontology_fix", False),
    ("parakeet_raw", "Parakeet raw ASR without bias", "parakeet_tdt_0.6b_v2", "raw_asr.jsonl", "raw_asr", False),
    ("parakeet_ontology", "Parakeet typeless ontology fix without bias", "parakeet_tdt_0.6b_v2", "typeless_ontology_fix.jsonl", "typeless_ontology_fix", False),
    ("parakeet_bias_raw", "Parakeet raw ASR with bias", "parakeet_tdt_0.6b_v2", "raw_asr_bias.jsonl", "raw_asr_bias", True),
    ("parakeet_bias_ontology", "Parakeet typeless ontology fix with bias", "parakeet_tdt_0.6b_v2", "bias_typeless_ontology_fix.jsonl", "typeless_ontology_fix", True),
    ("whisper_raw", "Whisper v3 raw ASR", "whisper_v3", "raw_asr.jsonl", "raw_asr", False),
    ("whisper_ontology", "Whisper v3 typeless ontology fix", "whisper_v3", "typeless_ontology_fix.jsonl", "typeless_ontology_fix", False),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--take", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    take = args.take
    output = args.output
    bundle_manifest, bundle = load_json(args.bundle / "manifest.json"), load_json(args.bundle / "bundle.json")
    eligible = {task["task_id"] for task in bundle["tasks"]}
    selected_by_config: dict[str, dict[str, dict[str, object]]] = {}
    coverage_configs: dict[str, object] = {}
    configurations = [(f"{key}_take{take}", f"{label}, take {take}", model, filename, variant, biasing)
                      for key, label, model, filename, variant, biasing in BASE_CONFIGURATIONS]
    for configuration_id, _, model, filename, _, _ in configurations:
        source_path = args.source / model / filename
        rows = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        selected = {}
        for row in rows:
            if row["take"] != take:
                continue
            task_id = row["source_task_id"].removesuffix("_verified")
            if task_id not in eligible:
                continue
            if task_id in selected:
                raise ValueError(f"duplicate normalized task_id for {configuration_id}: {task_id}")
            selected[task_id] = row
        selected_by_config[configuration_id] = selected
        coverage_configs[configuration_id] = {
            "source_path": str(source_path.relative_to(args.source)), "source_sha256": file_hash(source_path),
            "selected_task_count": len(selected), "missing_bundle_task_ids": sorted(eligible - set(selected)),
        }
    common_ids = set.intersection(*(set(rows) for rows in selected_by_config.values()))
    if len(common_ids) != 324:
        raise ValueError(f"expected 324 common tasks, found {len(common_ids)}")
    candidate_dir = output / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for configuration_id, _, model, _, variant, biasing in configurations:
        for task_id in sorted(common_ids):
            row = selected_by_config[configuration_id][task_id]
            candidate_id = f"{configuration_id}_{task_id}"
            candidate = {
                "schema_version": "1.0.0", "artifact_type": "candidate_transcript",
                "candidate_id": candidate_id, "task_id": task_id,
                "bundle_version": bundle_manifest["bundle_version"], "transcript": row["transcript"],
                "configuration": {"collection": "human_recordings", "model": model, "variant": variant,
                                  "biasing": biasing, "take": take, "source_row_task_id": row["task_id"],
                                  "audio": row["audio"], "dataset_revision": args.revision},
            }
            path = candidate_dir / f"{candidate_id}.json"
            write_canonical(path, candidate)
            entries.append({"configuration_id": configuration_id, "path": str(path.relative_to(output)), "content_hash": file_hash(path)})
    write_canonical(output / "coverage.json", {
        "bundle_version": bundle_manifest["bundle_version"], "bundle_task_count": len(eligible), "take": take,
        "common_task_count": len(common_ids), "common_task_ids": sorted(common_ids), "configurations": coverage_configs,
    })
    write_canonical(output / "batch-manifest.json", {
        "schema_version": "1.0.0", "artifact_type": "evaluation_batch_manifest",
        "bundle_version": bundle_manifest["bundle_version"], "max_concurrency": 20,
        "task_ids": sorted(common_ids),
        "configurations": [{"configuration_id": configuration_id, "label": label} for configuration_id, label, *_ in configurations],
        "candidates": entries,
    })
    print(json.dumps({"take": take, "output": str(output), "candidates": len(entries), "common_tasks": len(common_ids)}, sort_keys=True))


if __name__ == "__main__":
    main()
