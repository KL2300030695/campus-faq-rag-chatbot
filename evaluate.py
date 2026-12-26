"""Run the actual RAG pipeline and write an auditable Markdown test report."""

import argparse
import csv
from pathlib import Path

from rag import EMBEDDING_MODEL, GENERATION_MODEL, RELEVANCE_MODEL, REFUSAL
from rag import LocalLLM, Retriever, answer_question, load_records

EVALUATION_DIR = Path(__file__).parent / "evaluation"


def markdown_row(cells: list[str]) -> str:
    clean = [cell.replace("|", r"\|").replace("\n", " ") for cell in cells]
    return "| " + " | ".join(clean) + " |"


def main(*, validate_only: bool = False) -> None:
    records = load_records()
    record_by_id = {record.id: record for record in records}
    with (EVALUATION_DIR / "cases.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"category", "question", "expected_source"}
        # DictReader silently keeps only the last value for duplicate headers.
        headers = [name.strip() for name in (reader.fieldnames or [])]
        if len(headers) != len(set(headers)):
            raise ValueError("cases.csv contains duplicate column names")
        reader.fieldnames = headers
        missing = required.difference(headers)
        if missing:
            raise ValueError(f"cases.csv missing columns: {', '.join(sorted(missing))}")
        cases = []
        for row in reader:
            location = f"cases.csv line {reader.line_num}"
            if None in row or any(row[key] is None for key in required):
                raise ValueError(f"{location}: inconsistent field count")
            case = {key: row[key].strip() for key in required}
            if not case["category"] or not case["question"]:
                raise ValueError(f"{location}: category and question are required")
            source = case["expected_source"]
            if source and source not in record_by_id:
                raise ValueError(f"{location}: unknown FAQ source {source!r}")
            cases.append(case)
    if not cases:
        raise ValueError("cases.csv contains no evaluation cases")

    if validate_only:
        supported = sum(bool(case["expected_source"]) for case in cases)
        print(f"Validated {len(records)} FAQ records and {len(cases)} cases "
              f"({supported} answerable, {len(cases) - supported} expected refusals).")
        return

    retriever = Retriever(records)
    model = LocalLLM()
    rows = []
    hit_count = supported_count = passed_count = refused_count = unsupported_count = 0

    for case in cases:
        expected_id = case["expected_source"]
        expected = record_by_id[expected_id].answer if expected_id else REFUSAL
        result = answer_question(case["question"], retriever.search, model)
        actual_id = result.source.record.id if result.source else ""
        retrieved_ids = [match.record.id for match in result.retrieved]
        passed = result.text == expected and actual_id == expected_id
        if expected_id:
            supported_count += 1
            hit_count += expected_id in retrieved_ids
        else:
            unsupported_count += 1
            refused_count += passed
        passed_count += passed
        print(f"{'PASS' if passed else 'FAIL'} | {case['question']} | {actual_id or 'refusal'}", flush=True)
        rows.append(markdown_row([
            case["category"], case["question"], expected, result.text,
            expected_id or "—", actual_id or "—", ", ".join(retrieved_ids),
            "Yes" if passed else "No",
        ]))

    lines = [
        "# Test report", "",
        f"CPU pipeline: `{EMBEDDING_MODEL}`, FAISS, `{RELEVANCE_MODEL}`, and `{GENERATION_MODEL}`.",
        "Run `python evaluate.py` from the repository root to regenerate the results.", "",
        f"- Correct and grounded responses or refusals: **{passed_count}/{len(cases)}**.",
        f"- Expected source retrieved in the top four for answerable questions: **{hit_count}/{supported_count}**.",
        f"- Correct refusals on unsupported questions: **{refused_count}/{unsupported_count}**.", "",
        "A case passes when the returned text matches the expected answer or exact refusal and the source ID matches the expected source. For refusal cases the source must be absent.",
        "This is a small acceptance test for the bundled dataset.", "",
        "| Category | Question | Expected answer | Actual answer | Expected source | Actual source | Top four retrieved | Correctly grounded? |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *rows, "",
    ]
    report = EVALUATION_DIR / "test_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"{passed_count}/{len(cases)} cases passed. Report written to {report.relative_to(EVALUATION_DIR.parent)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Check FAQ data and evaluation cases without loading models or writing a report.",
    )
    main(validate_only=parser.parse_args().validate_only)
