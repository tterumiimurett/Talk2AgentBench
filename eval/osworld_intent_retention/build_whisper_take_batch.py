from __future__ import annotations

import argparse
import json
from pathlib import Path



from rubric_to_voice.canonical import file_hash, load_json, write_canonical


REVISION = "93e7056b503d3bfd2124ebf0953cd93ac79287eb"
CONFIGS = (
    ("whisper_raw", "Whisper v3 raw ASR", "raw_asr.jsonl", "raw_asr"),
    ("whisper_ontology", "Whisper v3 typeless ontology fix", "typeless_ontology_fix.jsonl", "typeless_ontology_fix"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--take", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--infeasible", action="store_true")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    take = args.take
    output = args.output
    bundle_dir = args.bundle
    manifest, bundle = load_json(bundle_dir / "manifest.json"), load_json(bundle_dir / "bundle.json")
    eligible = {task["task_id"] for task in bundle["tasks"]}
    selected_by_config = {}
    configs = [(f"{key}_take{take}", f"{label}, take {take}", filename, variant) for key, label, filename, variant in CONFIGS]
    for config_id, _, filename, _ in configs:
        rows = [json.loads(line) for line in (args.source / filename).read_text().splitlines() if line.strip()]
        selected = {row["source_task_id"].removesuffix("_verified"): row for row in rows
                    if row["take"] == take and row["source_task_id"].removesuffix("_verified") in eligible}
        selected_by_config[config_id] = selected
    common = set.intersection(*(set(value) for value in selected_by_config.values()))
    expected = 27 if args.infeasible else 324
    if len(common) != expected: raise ValueError(f"expected {expected} common tasks, found {len(common)}")
    candidate_dir = output / "candidates"; candidate_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for config_id, _, filename, variant in configs:
        for task_id in sorted(common):
            row = selected_by_config[config_id][task_id]; candidate_id = f"{config_id}_{task_id}"
            candidate = {"schema_version": "1.0.0", "artifact_type": "candidate_transcript",
                         "candidate_id": candidate_id, "task_id": task_id, "bundle_version": manifest["bundle_version"],
                         "transcript": row["transcript"],
                         "configuration": {"collection": "human_recordings", "model": "whisper_v3", "variant": variant,
                                           "biasing": False, "take": take, "source_row_task_id": row["task_id"],
                                           "audio": row["audio"], "dataset_revision": args.revision}}
            path = candidate_dir / f"{candidate_id}.json"; write_canonical(path, candidate)
            entries.append({"configuration_id": config_id, "path": str(path.relative_to(output)), "content_hash": file_hash(path)})
    write_canonical(output / "batch-manifest.json", {
        "schema_version": "1.0.0", "artifact_type": "evaluation_batch_manifest", "bundle_version": manifest["bundle_version"],
        "max_concurrency": 20, "task_ids": sorted(common),
        "configurations": [{"configuration_id": config_id, "label": label} for config_id, label, *_ in configs],
        "candidates": entries,
    })
    print(json.dumps({"take": take, "infeasible": args.infeasible, "tasks": len(common), "candidates": len(entries),
                      "bundle": str(bundle_dir), "output": str(output)}, sort_keys=True))


if __name__ == "__main__": main()
