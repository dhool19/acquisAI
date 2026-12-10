import argparse
import asyncio
import json
import math
import os
import re
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

DEFAULT_DATASET = Path(__file__).with_name("evaluation_questions.json")
CITATION = re.compile(r"\[([1-9]\d*)\]")
REFERENCE_ID = re.compile(
    r"^\s*Reference ID:\s*(S[1-9]\d*)\s*$",
    re.MULTILINE,
)
ABSTENTION = re.compile(
    r"\b(?:i (?:could not|couldn't|cannot|can't|did not|didn't) find"
    r"|i don't have enough information|(?:provision|answer|information) "
    r"(?:was not found|is not available|is not present))\b",
    re.IGNORECASE,
)


def ask(url, question, timeout, document_id=None):
    body = {"question": question}
    if document_id:
        body["document_id"] = document_id
    request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload.get("answer"), str):
        raise ValueError("The /ask response is missing a string answer.")
    if not isinstance(payload.get("context"), str) or not isinstance(
        payload.get("sources"), list
    ):
        raise ValueError("The /ask response must include context and sources.")
    return payload


def split_context(context):
    return [chunk.strip() for chunk in context.split("\n\n---\n\n") if chunk.strip()]


def check_citation_ids(answer, sources):
    cited_ids = list(dict.fromkeys(CITATION.findall(answer)))
    card_ids = [str(source["source_id"]) for source in sources]
    expected_ids = [str(number) for number in range(1, len(cited_ids) + 1)]

    return bool(cited_ids) and cited_ids == card_ids == expected_ids


def check_expected_pages(sources, expected_sources):
    pages_by_file = {}
    for source in sources:
        pages_by_file.setdefault(source.get("file_name"), set()).update(
            source.get("pages", [])
        )
    return all(
        set(expected["pdf_pages"]) <= pages_by_file.get(expected["file_name"], set())
        for expected in expected_sources
    )


async def evaluate(args, cases, faithfulness=None, context_recall=None):
    rows = []
    for case in cases:
        row = dict(case)
        rows.append(row)
        try:
            payload = ask(
                args.ask_url, case["question"], args.timeout, args.document_id
            )
        except (OSError, ValueError) as error:
            row["api_error"] = str(error)
            print(f"{case['id']}: API error: {error}")
            continue

        answer = payload["answer"]
        chunks = split_context(payload["context"])
        sources = payload["sources"]
        missing_declaration = bool(
            re.search(
                r"\bDeclaration\s+\d+\s+was not found in the retrieved\b",
                answer,
                flags=re.IGNORECASE,
            )
        )
        abstained = (
            bool(ABSTENTION.search(answer))
            or missing_declaration
            or answer.strip().lower()
            == "the selected document does not provide this information."
        )
        row.update(
            answer=answer,
            retrieved_contexts=chunks,
            sources=sources,
            abstention_detected=abstained,
            citation_ids_match=check_citation_ids(answer, sources),
        )

        if not case["answerable"]:
            row["abstention_pass"] = (
                abstained and not sources and not CITATION.search(answer)
            )
            print(f"{case['id']}: abstention_pass={row['abstention_pass']}")
            continue

        expected = case.get("expected_sources")
        row["expected_pages_match"] = (
            row["citation_ids_match"] and check_expected_pages(sources, expected)
            if expected
            else None
        )
        row["context_recall"] = None
        row["faithfulness"] = None
        if not chunks:
            row["context_recall"] = 0.0
        elif context_recall is not None:
            try:
                result = await context_recall.ascore(
                    user_input=case["question"],
                    retrieved_contexts=chunks,
                    reference=case["reference"],
                )
                score = float(result.value)
                row["context_recall"] = score if math.isfinite(score) else None
            except Exception as error:
                row["context_recall_error"] = str(error)

        if faithfulness is not None and chunks and answer.strip() and not abstained:
            try:
                result = await faithfulness.ascore(
                    user_input=case["question"],
                    retrieved_contexts=chunks,
                    response=answer,
                )
                score = float(result.value)
                row["faithfulness"] = score if math.isfinite(score) else None
            except Exception as error:
                row["faithfulness_error"] = str(error)
        print(
            f"{case['id']}: recall={row['context_recall']}, "
            f"faithfulness={row['faithfulness']}, citation_ids_match={row['citation_ids_match']}"
        )
    return rows


def summarize(rows):
    completed = [row for row in rows if "api_error" not in row]
    answerable = [row for row in completed if row["answerable"]]
    unanswerable = [row for row in completed if not row["answerable"]]
    summary = {
        "cases": len(rows),
        "api_errors": len(rows) - len(completed),
        "judge_errors": sum(
            "faithfulness_error" in row or "context_recall_error" in row
            for row in completed
        ),
        "answerable_cases_completed": len(answerable),
        "answerable_abstentions_detected": sum(
            row["abstention_detected"] for row in answerable
        ),
        "citation_id_passes": sum(row["citation_ids_match"] for row in answerable),
        "expected_page_passes": sum(
            row["expected_pages_match"] is True for row in answerable
        ),
        "expected_page_cases": sum(
            row["expected_pages_match"] is not None for row in answerable
        ),
        "unanswerable_cases_completed": len(unanswerable),
        "abstention_passes": sum(row["abstention_pass"] for row in unanswerable),
    }
    for metric in ("context_recall", "faithfulness"):
        scores = [row[metric] for row in answerable if row[metric] is not None]
        summary[metric] = {
            "mean": mean(scores) if scores else None,
            "scored": len(scores),
        }
    return summary


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ask-url", default="http://127.0.0.1:8000/ask")
    parser.add_argument(
        "--document-id", help="Scope every question to this uploaded PDF"
    )
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument(
        "--output", type=Path, default=Path("rag_evaluation_results.json")
    )
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))[: args.limit]

    if args.no_judge:
        rows = await evaluate(args, cases)
    else:
        from dotenv import load_dotenv
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextRecall, Faithfulness

        load_dotenv()
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("Set OPENAI_API_KEY in the environment or your backend .env.")
        async with AsyncOpenAI(timeout=args.timeout) as client:
            judge = llm_factory(args.judge_model, client=client, max_tokens=4096)
            rows = await evaluate(
                args, cases, Faithfulness(llm=judge), ContextRecall(llm=judge)
            )

    summary = summarize(rows)
    report = {
        "ask_url": args.ask_url,
        "judge_model": None if args.no_judge else args.judge_model,
        "summary": summary,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Results saved to {args.output}")
    return int(bool(summary["api_errors"] or summary["judge_errors"]))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
