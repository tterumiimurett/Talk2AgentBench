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
    manifest, bundle = load_json(args.bundle / "manifest.json"), load_json(args.bundle / "bundle.json")
    task_ids = {task["task_id"] for task in bundle["tasks"]}
    configs = [(f"{key}_take{take}", f"{label}, infeasible diagnostic, take {take}", model, filename, variant, biasing)
               for key, label, model, filename, variant, biasing in BASE_CONFIGURATIONS]
    selected_by_config = {}
    for config_id, _, model, filename, _, _ in configs:
        rows = [json.loads(line) for line in (args.source / model / filename).read_text().splitlines() if line.strip()]
        selected = {row["source_task_id"].removesuffix("_verified"): row for row in rows
                    if row["take"] == take and row["source_task_id"].removesuffix("_verified") in task_ids}
        if set(selected) != task_ids: raise ValueError(f"{config_id} does not cover all 27 infeasible tasks")
        selected_by_config[config_id] = selected
    candidate_dir = output / "candidates"; candidate_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for config_id, _, model, _, variant, biasing in configs:
        for task_id in sorted(task_ids):
            row = selected_by_config[config_id][task_id]
            candidate_id = f"{config_id}_{task_id}"
            candidate = {"schema_version": "1.0.0", "artifact_type": "candidate_transcript",
                         "candidate_id": candidate_id, "task_id": task_id, "bundle_version": manifest["bundle_version"],
                         "transcript": row["transcript"],
                         "configuration": {"collection": "human_recordings", "model": model, "variant": variant,
                                           "biasing": biasing, "take": take, "source_row_task_id": row["task_id"],
                                           "audio": row["audio"], "dataset_revision": args.revision}}
            path = candidate_dir / f"{candidate_id}.json"; write_canonical(path, candidate)
            entries.append({"configuration_id": config_id, "path": str(path.relative_to(output)), "content_hash": file_hash(path)})
    write_canonical(output / "batch-manifest.json", {
        "schema_version": "1.0.0", "artifact_type": "evaluation_batch_manifest", "bundle_version": manifest["bundle_version"],
        "max_concurrency": 20, "task_ids": sorted(task_ids),
        "configurations": [{"configuration_id": config_id, "label": label} for config_id, label, *_ in configs],
        "candidates": entries,
    })
    print(json.dumps({"take": take, "tasks": len(task_ids), "candidates": len(entries), "output": str(output)}, sort_keys=True))


if __name__ == "__main__": main()
