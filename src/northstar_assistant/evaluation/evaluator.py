import json
import math
import re
from pathlib import Path
from statistics import mean

from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


GROUND_TRUTH_PATH = (
    Path(__file__).parent / "ground_truth.json"
)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace(",", "")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in normalize_text(text).split()
        if token not in ENGLISH_STOP_WORDS
    ]


def normalize_source(source: str) -> str:
    source = source.replace("\\", "/")
    return source.split("/")[-1].lower()


def extract_source(document) -> str:
    return normalize_source(
        str(document.metadata.get("source", "unknown"))
    )


def token_f1(
    expected_answer: str,
    generated_answer: str
) -> float:
    expected_tokens = tokenize(expected_answer)
    generated_tokens = tokenize(generated_answer)

    if not expected_tokens or not generated_tokens:
        return 0.0

    expected_counts = {}

    for token in expected_tokens:
        expected_counts[token] = (
            expected_counts.get(token, 0) + 1
        )

    common = 0

    for token in generated_tokens:
        count = expected_counts.get(token, 0)

        if count > 0:
            common += 1
            expected_counts[token] = count - 1

    precision = common / len(generated_tokens)
    recall = common / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def keyword_coverage(
    answer: str,
    expected_keywords: list[str]
) -> float:
    if not expected_keywords:
        return 1.0

    normalized_answer = normalize_text(answer)

    matched = sum(
        normalize_text(keyword) in normalized_answer
        for keyword in expected_keywords
    )

    return matched / len(expected_keywords)


def forbidden_keyword_rate(
    answer: str,
    forbidden_keywords: list[str]
) -> float:
    if not forbidden_keywords:
        return 0.0

    normalized_answer = normalize_text(answer)

    matched = sum(
        normalize_text(keyword) in normalized_answer
        for keyword in forbidden_keywords
    )

    return matched / len(forbidden_keywords)


def calculate_retrieval_metrics(
    retrieved_sources: list[str],
    expected_sources: list[str],
    k: int
) -> dict:
    retrieved = [
        normalize_source(source)
        for source in retrieved_sources[:k]
    ]

    expected = {
        normalize_source(source)
        for source in expected_sources
    }

    relevant_positions = [
        index + 1
        for index, source in enumerate(retrieved)
        if source in expected
    ]

    relevant_retrieved = len(
        set(retrieved) & expected
    )

    precision = (
        relevant_retrieved / len(retrieved)
        if retrieved
        else 0.0
    )

    recall = (
        relevant_retrieved / len(expected)
        if expected
        else 0.0
    )

    hit_rate = 1.0 if relevant_positions else 0.0

    reciprocal_rank = (
        1 / relevant_positions[0]
        if relevant_positions
        else 0.0
    )

    average_precision_parts = []
    relevant_seen = 0

    for position, source in enumerate(retrieved, start=1):
        if source in expected:
            relevant_seen += 1
            average_precision_parts.append(
                relevant_seen / position
            )

    average_precision = (
        sum(average_precision_parts) / len(expected)
        if expected
        else 0.0
    )

    dcg = sum(
        1 / math.log2(position + 1)
        for position in relevant_positions
    )

    ideal_hits = min(len(expected), k)

    idcg = sum(
        1 / math.log2(position + 1)
        for position in range(1, ideal_hits + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"hit_rate@{k}": hit_rate,
        "reciprocal_rank": reciprocal_rank,
        "average_precision": average_precision,
        f"ndcg@{k}": ndcg
    }


def calculate_generation_metrics(
    answer: str,
    expected_answer: str,
    expected_keywords: list[str],
    forbidden_keywords: list[str]
) -> dict:
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    rouge = scorer.score(
        expected_answer,
        answer
    )

    return {
        "token_f1": token_f1(
            expected_answer,
            answer
        ),
        "rouge1": rouge["rouge1"].fmeasure,
        "rouge2": rouge["rouge2"].fmeasure,
        "rougeL": rouge["rougeL"].fmeasure,
        "keyword_coverage": keyword_coverage(
            answer,
            expected_keywords
        ),
        "forbidden_keyword_rate":
            forbidden_keyword_rate(
                answer,
                forbidden_keywords
            )
    }


def average_metrics(results: list[dict]) -> dict:
    metric_values = {}

    for result in results:
        metrics = {
            **result["retrieval_metrics"],
            **result["generation_metrics"]
        }

        for name, value in metrics.items():
            metric_values.setdefault(name, []).append(value)

    return {
        name: mean(values)
        for name, values in metric_values.items()
    }


class NorthstarEvaluator:

    def __init__(
        self,
        retriever,
        rag_chain,
        top_k: int = 5
    ):
        self.retriever = retriever
        self.rag_chain = rag_chain
        self.top_k = top_k

    def load_ground_truth(self) -> list[dict]:
        with open(
            GROUND_TRUTH_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def evaluate_case(self, case: dict) -> dict:
        question = case["question"]

        documents = self.retriever.invoke(question)
        documents = documents[:self.top_k]

        retrieved_sources = [
            extract_source(document)
            for document in documents
        ]

        answer = self.rag_chain.invoke({
            "question": question,
            "history": []
        })

        retrieval_metrics = calculate_retrieval_metrics(
            retrieved_sources=retrieved_sources,
            expected_sources=case["expected_sources"],
            k=self.top_k
        )

        generation_metrics = calculate_generation_metrics(
            answer=answer,
            expected_answer=case["expected_answer"],
            expected_keywords=case.get(
                "expected_keywords",
                []
            ),
            forbidden_keywords=case.get(
                "forbidden_keywords",
                []
            )
        )

        return {
            "id": case["id"],
            "category": case["category"],
            "question": question,
            "expected_answer": case["expected_answer"],
            "generated_answer": answer,
            "expected_sources": case["expected_sources"],
            "retrieved_sources": retrieved_sources,
            "retrieval_metrics": retrieval_metrics,
            "generation_metrics": generation_metrics
        }

    def run(self) -> dict:
        ground_truth = self.load_ground_truth()

        results = [
            self.evaluate_case(case)
            for case in ground_truth
        ]

        return {
            "dataset_size": len(results),
            "top_k": self.top_k,
            "summary": average_metrics(results),
            "results": results
        }