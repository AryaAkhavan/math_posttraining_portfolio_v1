import json
from pathlib import Path
import tempfile
import unittest

from scripts.train_grpo import (
    validate_grpo_resume_checkpoint,
    validate_reward_record_sequence,
)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def reward_records(rows: list[dict], group_size: int) -> list[dict]:
    records = []
    for call_index, row in enumerate(rows):
        for position in range(group_size):
            records.append(
                {
                    "call_index": call_index,
                    "position_in_call": position,
                    "example_id": row["example_id"],
                    "completion": "\\boxed{1}",
                    "reference_answer": "1",
                    "reward": 1.0,
                }
            )
    return records


class GrpoResumeValidationTest(unittest.TestCase):
    def test_complete_state_and_consumed_prefix_are_accepted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            prior_dir = root / "prior"
            checkpoint = prior_dir / "checkpoint-2"
            incomplete_adapter = prior_dir / "incomplete_adapter_step_2"
            checkpoint.mkdir(parents=True)
            incomplete_adapter.mkdir()
            adapter_bytes = b"same adapter bytes"
            (checkpoint / "adapter_model.safetensors").write_bytes(adapter_bytes)
            (incomplete_adapter / "adapter_model.safetensors").write_bytes(
                adapter_bytes
            )
            for name in [
                "adapter_config.json",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
                "training_args.bin",
            ]:
                (checkpoint / name).write_bytes(b"present")
            write_json(checkpoint / "trainer_state.json", {"global_step": 2})

            rows = [
                {"example_id": "fixed-0"},
                {"example_id": "fixed-1"},
                {"example_id": "fixed-2"},
                {"example_id": "fixed-3"},
            ]
            records = reward_records(rows[:2], group_size=4)
            (prior_dir / "reward_alignment.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            write_json(
                prior_dir / "finite_training_audit.json",
                {
                    "events": [
                        {
                            "event": "train_end",
                            "global_step": 2,
                            "adapter_digest": "checkpoint-digest",
                        }
                    ]
                },
            )
            prior_summary = prior_dir / "summary.json"
            write_json(
                prior_summary,
                {
                    "status": "INCOMPLETE",
                    "source_sft_adapter_digest": "source-digest",
                    "recovery_state_complete": True,
                    "recovery_checkpoint": str(checkpoint),
                    "global_step": 2,
                    "adapter_artifact": str(incomplete_adapter),
                    "production_tensor_audits": [{}, {}],
                },
            )

            audit, loaded_records = validate_grpo_resume_checkpoint(
                checkpoint=checkpoint,
                prior_summary_path=prior_summary,
                expected_source_digest="source-digest",
                configured_updates=4,
                group_size=4,
                rows=rows,
            )

            self.assertEqual(audit["checkpoint_global_step"], 2)
            self.assertEqual(
                audit["expected_checkpoint_adapter_digest"], "checkpoint-digest"
            )
            self.assertEqual(loaded_records, records)

    def test_resumed_reward_group_must_match_fixed_dataset_position(self):
        rows = [{"example_id": "fixed-0"}, {"example_id": "fixed-1"}]
        records = reward_records([{"example_id": "wrong"}], group_size=4)
        for record in records:
            record["call_index"] = 1

        with self.assertRaisesRegex(AssertionError, "fixed dataset row"):
            validate_reward_record_sequence(
                records,
                rows,
                group_size=4,
                first_call_index=1,
                expected_groups=1,
            )


if __name__ == "__main__":
    unittest.main()
