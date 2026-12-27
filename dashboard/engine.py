"""Run the repository's keyword baseline and MiniLM with mean pooling."""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from policy_data import policies
from evaluation_data import evaluation_cases
from retriever import retrieve_policy

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DOCS = {p["id"]: p for p in policies}
PASSAGES = [p["topic"] + ". " + p["content"] for p in policies]
SNAPSHOT = HERE / "scores.json"


class MiniLM:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download

        def asset(name):
            return hf_hub_download(MODEL, name, revision=REVISION)
        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(asset("onnx/model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.index = self.encode(PASSAGES)

    def encode(self, texts):
        items = self.tokenizer.encode_batch(texts)
        ids = np.array([t.ids for t in items], dtype=np.int64)
        mask = np.array([t.attention_mask for t in items], dtype=np.int64)
        outputs = self.model.run(None, {"input_ids": ids, "attention_mask": mask,
                                       "token_type_ids": np.zeros_like(ids)})[0]
        vectors = (outputs * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def scores(self, questions):
        return np.vstack([self.encode(questions[i:i+8]) @ self.index.T
                          for i in range(0, len(questions), 8)]).tolist()


def saved_scores():
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    if (data["passages"] == PASSAGES and data["revision"] == REVISION
            and data["questions"] == [c["question"] for c in evaluation_cases]):
        return data["scores"]
    return None


def rank(scores):
    return sorted(zip(DOCS, scores, strict=True), key=lambda x: -x[1])


def predict(scores, threshold, margin):
    (first, best), (_, second) = rank(scores)[:2]
    if best < threshold:
        return None, "Below minimum similarity"
    if best - second < margin:
        return None, "Top two policies too close"
    return first, "Accepted"


def evaluate(cases, scores, threshold, margin):
    records = []
    for i, (case, values) in enumerate(zip(cases, scores, strict=True), 1):
        expected = case["expected_policy"]
        keyword = (retrieve_policy(case["question"]) or {}).get("id")
        chosen, reason = predict(values, threshold, margin)
        top, second = rank(values)[:2]
        records.append(dict(case=i, question=case["question"], category=case["category"],
                            expected=expected or "NONE", semantic=chosen or "NONE",
                            keyword=keyword or "NONE", semantic_hit=chosen == expected,
                            keyword_hit=keyword == expected, best_match=top[0],
                            similarity=round(top[1], 5), gap=round(top[1] - second[1], 5),
                            decision=reason, evidence_label=case.get("expected_sufficiency", "Unlabeled"),
                            min_similarity=threshold, min_gap=margin))
    return records


def load_csv(raw):
    if len(raw) > 100000:
        raise ValueError("Keep the file under 100 KB.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if not {"question", "expected_policy"}.issubset(reader.fieldnames or []):
        raise ValueError("Include the question and expected_policy columns.")
    cases = []
    for n, row in enumerate(reader, 2):
        q = (row.get("question") or "").strip()
        label = (row.get("expected_policy") or "").strip().upper()
        if not q or len(q) > 400 or label not in [*DOCS, "NONE"]:
            raise ValueError(f"Row {n} needs a question of 1–400 characters and a policy ID or NONE.")
        cases.append({"question": q, "expected_policy": None if label == "NONE" else label,
                      "category": "custom"})
        if len(cases) > 50:
            raise ValueError("Use at most 50 questions per file.")
    if not cases:
        raise ValueError("Add at least one question.")
    return cases


def export(records):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(records[0].keys())
    for record in records:
        writer.writerow(["'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                         for v in record.values()])
    return buf.getvalue().encode("utf-8-sig")


if __name__ == "__main__":
    questions = [case["question"] for case in evaluation_cases]
    scores = MiniLM().scores(questions)
    SNAPSHOT.write_text(json.dumps(dict(revision=REVISION, passages=PASSAGES,
                                        questions=questions, scores=scores), indent=2), encoding="utf-8")
    rows = evaluate(evaluation_cases, scores, 0.30, 0.08)
    print(len(rows), sum(r["semantic_hit"] for r in rows), sum(r["keyword_hit"] for r in rows))

