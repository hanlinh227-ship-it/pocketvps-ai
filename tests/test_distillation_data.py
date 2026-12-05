import json
import tempfile
import unittest
from pathlib import Path

from research.distillation.generate_teacher_data import (
    prompt_fingerprint,
    request_fingerprint,
    read_prompts,
    validate_endpoint,
)
from research.distillation.train_gkd import (
    load_chat_jsonl,
    verify_tokenizer_compatibility,
)
from research.distillation.train_sequence_kd import load_prompt_completion


class FakeTokenizer:
    def __init__(self, vocab, bos=1, eos=2, unk=0):
        self._vocab = vocab
        self.bos_token_id = bos
        self.eos_token_id = eos
        self.unk_token_id = unk

    def get_vocab(self):
        return self._vocab


class DistillationDataTests(unittest.TestCase):
    def test_local_endpoint_allowed(self):
        self.assertEqual(
            validate_endpoint("http://127.0.0.1:8080/v1", allow_remote=False),
            "http://127.0.0.1:8080/v1/chat/completions",
        )

    def test_remote_endpoint_requires_opt_in_and_https(self):
        with self.assertRaises(ValueError):
            validate_endpoint("https://teacher.example/v1", allow_remote=False)
        with self.assertRaises(ValueError):
            validate_endpoint("http://teacher.example/v1", allow_remote=True)
        self.assertEqual(
            validate_endpoint("https://teacher.example/v1", allow_remote=True),
            "https://teacher.example/v1/chat/completions",
        )

    def test_prompt_fingerprint_is_stable(self):
        messages = [{"role": "user", "content": "hello"}]
        self.assertEqual(prompt_fingerprint(messages), prompt_fingerprint(messages))

    def test_request_fingerprint_includes_teacher_settings(self):
        messages = [{"role": "user", "content": "hello"}]
        first = request_fingerprint(messages, "teacher-a", 0.2, 256)
        self.assertEqual(first, request_fingerprint(messages, "teacher-a", 0.2, 256))
        self.assertNotEqual(first, request_fingerprint(messages, "teacher-b", 0.2, 256))
        self.assertNotEqual(first, request_fingerprint(messages, "teacher-a", 0.7, 256))

    def test_read_prompts_accepts_messages_and_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(
                json.dumps({"prompt": "first"}) + "\n" +
                json.dumps({"messages": [{"role": "user", "content": "second"}]}) + "\n",
                encoding="utf-8",
            )
            rows = read_prompts(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0][0]["content"], "first")

    def test_gkd_dataset_loader_accepts_chatml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Answer"},
                ]}) + "\n",
                encoding="utf-8",
            )
            rows = load_chat_jsonl(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["messages"][-1]["content"], "Answer")

    def test_sequence_kd_splits_last_assistant_as_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Teacher answer"},
                ]}) + "\n",
                encoding="utf-8",
            )
            rows = load_prompt_completion(path)
            self.assertEqual(rows[0]["prompt"][-1]["content"], "Question")
            self.assertEqual(rows[0]["completion"][0]["content"], "Teacher answer")

    def test_tokenizer_vocab_mismatch_is_rejected(self):
        student = FakeTokenizer({"a": 0, "b": 1})
        teacher = FakeTokenizer({"a": 1, "b": 0})
        with self.assertRaises(ValueError):
            verify_tokenizer_compatibility(student, teacher)

    def test_matching_tokenizer_vocab_is_accepted(self):
        student = FakeTokenizer({"a": 0, "b": 1})
        teacher = FakeTokenizer({"a": 0, "b": 1})
        verify_tokenizer_compatibility(student, teacher)


if __name__ == "__main__":
    unittest.main()
