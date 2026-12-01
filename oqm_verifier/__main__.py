"""Run the verifier from the command line."""

import argparse
import json
import logging
import os
from pathlib import Path
import re
import sys
from uuid import UUID


from oqm_verifier.paths import PROJECT_DIR
from oqm_verifier.ingest.ingestion_settings import EMBEDDING_MODEL_SETTINGS

BGE_REVISION = str(EMBEDDING_MODEL_SETTINGS["revision"])
logger = logging.getLogger(__name__)


def _configure_logging(pdf_path: Path, *, debug_parse: bool = False) -> Path:
    """Log to the console and to a PDF- and process-specific run file."""
    logging.disable(logging.NOTSET)
    log_dir = PROJECT_DIR / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_pdf_name = re.sub(r"[^A-Za-z0-9._-]+", "_", pdf_path.stem) or "pdf"
    log_path = log_dir / f"{safe_pdf_name}_{os.getpid()}.log"
    log_format = "%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
        force=True,
    )
    # Keep application stage logs at INFO while suppressing verbose library internals.
    for logger_name in ("docling", "transformers", "huggingface_hub"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    if debug_parse:
        logging.getLogger("oqm_verifier.formula_crop").setLevel(logging.DEBUG)
    logging.getLogger(__name__).info("Run log file: %s", log_path)
    return log_path


def _write_provenance_warnings(warnings: list[str]) -> Path:
    """Write provenance diagnostics to a process-specific sidecar log."""
    log_dir = PROJECT_DIR / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"provenance_warning_{os.getpid()}.log"
    lines = [f"Provenance warning: {warning}" for warning in warnings]
    log_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    return log_path


def _report_font_mappings(pdf: Path, conflicts, *, log_enabled: bool) -> None:
    """Report font conflicts from the shared PyMuPDF scan, when requested."""
    if not conflicts:
        message = f"No font mapping conflicts found: file={pdf.name}"
        logger.info(message) if log_enabled else print(message)
        return

    for conflict in conflicts:
        message = (
            f"PDF font mapping conflict: page={conflict.page} font={conflict.font} "
            f"code=0x{conflict.code:02X} glyph=/{conflict.glyph_name} "
            f"expected={conflict.expected!r} ToUnicode={conflict.mapped!r}"
        )
        logger.warning(message) if log_enabled else print(f"WARNING: {message}")


def _run_evaluation(question: str, proposed_answer: str) -> None:
    """Evaluate an answer and print the verdict with its cited sources."""
    logging.disable(logging.NOTSET)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )

    from oqm_verifier.storage.database import Database
    from oqm_verifier.rag.RAG_pipeline import evaluate_answer

    database = Database()
    try:
        result = evaluate_answer(
            database, question=question, proposed_answer=proposed_answer
        )
    finally:
        database.close()

    evaluation = result.evaluation
    evidence_by_id = {item.evidence_id: item for item in result.evidence}
    citations = []
    for evidence_id in evaluation.evidence_ids:
        item = evidence_by_id[evidence_id]
        citations.append({
            "evidence_id": evidence_id,
            "document_name": item.document_name,
            "document_version_id": str(item.document_version_id),
            "section_heading": item.section_heading,
            "page_numbers": item.page_numbers,
            "item_refs": item.item_refs,
        })
    print(json.dumps({
        "verdict": evaluation.verdict,
        "explanation": evaluation.explanation,
        "evidence_ids": evaluation.evidence_ids,
        "citations": citations,
    }, ensure_ascii=False, indent=2))


def _run_quiz(topic: str, difficulty: str, document_names: list[str] | None) -> None:
    from oqm_verifier.rag.quiz import generate_question, grade_question
    from oqm_verifier.storage.database import Database

    database = Database()
    try:
        turn = generate_question(
            database, topic, difficulty=difficulty, document_names=document_names
        )
    finally:
        database.close()

    print(turn.question)
    learner_answer = input("Your answer: ").strip()
    result = grade_question(turn, learner_answer)
    print(f"{result.evaluation.verdict}: {result.evaluation.explanation}")
    if result.evaluation.evidence_ids:
        pages = ", ".join(map(str, turn.evidence.page_numbers))
        source = f"{turn.evidence.document_name}, PDF pages {pages}"
        if turn.evidence.section_heading:
            source += f" — {turn.evidence.section_heading}"
        print(f"Source: {source}")


def _run_answer(question: str, *, show_cost: bool = False) -> None:
    from contextlib import redirect_stdout

    from oqm_verifier.rag.answer_finder import find_answer
    from oqm_verifier.storage.database import Database

    database = Database()
    try:
        with redirect_stdout(sys.stderr):
            result = find_answer(database, question)
    finally:
        database.close()
    print(result.answer or "The available sources do not provide enough evidence to answer.")
    if show_cost:
        cost = result.estimated_cost_usd
        display_cost = "unavailable" if cost is None else f"${cost:.8f}"
        print(f"Estimated API cost for this answer: {display_cost}")
        print("Remaining API credit balance: see OpenAI's API billing overview.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="oqm_verifier")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-page", help="Write one PDF page build as JSON.")
    prepare.add_argument("pdf", type=Path, help="PDF path or filename in source_truth.")
    prepare.add_argument("page", type=int, help="Physical PDF page, counting from 1.")
    prepare.add_argument("--output", type=Path, help="Optional destination JSON path.")
    prepare.add_argument(
        "--log-enabled", action="store_true",
        help="Write timestamped logs to the console and outputs/logs/.",
    )
    prepare.add_argument(
        "--debug_parse", action="store_true",
        help="Log formula and neighboring-span geometry; also enables run logging.",
    )
    prepare.add_argument(
        "--check-font-mappings", action="store_true",
        help="Check PDF font glyph names against ToUnicode before preparation.",
    )

    ingest = commands.add_parser(
        "ingest", help="Prepare a complete PDF and insert its build into the database."
    )
    ingest.add_argument("pdf", type=Path, help="PDF path or filename in source_truth.")
    ingest.add_argument(
        "--revision", default=BGE_REVISION,
        help="Exact Hugging Face BGE model revision (default: the Phase 1 pinned revision).",
    )
    ingest.add_argument(
        "--verify-existing", action="store_true",
        help="Prepare the PDF and compare it with Postgres without writing or initializing schema.",
    )
    ingest.add_argument(
        "--log-enabled", action="store_true",
        help="Write timestamped logs to the console and outputs/logs/.",
    )
    ingest.add_argument(
        "--debug_parse", action="store_true",
        help="Log formula and neighboring-span geometry; also enables run logging.",
    )
    ingest.add_argument(
        "--check-font-mappings", action="store_true",
        help="Check PDF font glyph names against ToUnicode before ingest or verification.",
    )

    publish = commands.add_parser(
        "publish", help="Activate an exact staged version after human review."
    )
    publish.add_argument("version_id", type=UUID, help="Approved staged version UUID.")

    evaluate = commands.add_parser(
        "evaluate", help="Evaluate a proposed answer against indexed sources."
    )
    evaluate.add_argument("question", help="Question the proposed answer addresses.")
    evaluate.add_argument("proposed_answer", help="Answer to evaluate.")

    quiz = commands.add_parser("quiz", help="Run one source-grounded quiz question.")
    quiz.add_argument("topic", help="Topic from the indexed PDFs.")
    quiz.add_argument("--difficulty", default="introductory")
    quiz.add_argument("--pdf", nargs="+", help="Limit retrieval to these space-separated indexed PDF names.")

    answer = commands.add_parser("answer", help="Answer from all active READY documents in PostgreSQL.")
    answer.add_argument("question", help="Question to answer from the indexed corpus.")
    answer.add_argument("--cost", action="store_true", help="Show the estimated API cost of this answer.")

    args = parser.parse_args()

    if args.command == "answer":
        try:
            _run_answer(args.question, show_cost=args.cost)
        except (RuntimeError, ValueError) as error:
            answer.error(str(error))
        return

    if args.command == "quiz":
        try:
            _run_quiz(args.topic, args.difficulty, args.pdf)
        except (EOFError, LookupError, RuntimeError, ValueError) as error:
            quiz.error(str(error) or "No learner answer was provided.")
        return

    if args.command == "evaluate":
        if not args.question.strip() or not args.proposed_answer.strip():
            evaluate.error("question and proposed answer must not be empty")
        _run_evaluation(args.question, args.proposed_answer)
        return

    if args.command == "publish":
        from oqm_verifier.storage.database import Database
        from oqm_verifier.storage.publication import publish_version

        database = Database()
        try:
            publish_version(database, args.version_id)
        except (LookupError, OSError, RuntimeError) as error:
            publish.error(str(error))
        finally:
            database.close()
        print(f"Published READY version: {args.version_id}")
        return

    pdf = args.pdf.expanduser()
    if pdf == Path(pdf.name) and not pdf.is_file():
        pdf = PROJECT_DIR / "source_truth" / pdf
    if args.log_enabled or args.debug_parse:
        _configure_logging(pdf, debug_parse=args.debug_parse)
    else:
        logging.disable(logging.CRITICAL)

    if args.command == "prepare-page":
        if args.page < 1:
            prepare.error("page must be at least 1")
        if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
            prepare.error(f"PDF not found: {pdf}")
        output = args.output or PROJECT_DIR / "outputs" / f"{pdf.stem}.page-{args.page}.json"
        output = output.expanduser()
        if output.suffix.lower() != ".json":
            prepare.error("the output path must end in .json")
        if output.exists() or output.is_symlink():
            prepare.error(f"output already exists: {output}")

        from oqm_verifier.ingest.pdf_text_mapping_check import scan_pdf
        pdf_scan = scan_pdf(pdf)
        if args.log_enabled:
            logger.info(
                "PyMuPDF scan complete: file=%s visual_regions=%d",
                pdf.name, len(pdf_scan.visual_regions),
            )
        if args.check_font_mappings:
            _report_font_mappings(
                pdf, pdf_scan.mapping_conflicts, log_enabled=args.log_enabled
            )

        from oqm_verifier.ingest.ingestion import dump_prepared_build, prepare_page_build

        build = prepare_page_build(
            pdf, args.page, revision=BGE_REVISION, pdf_scan=pdf_scan
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as destination:
            dump_prepared_build(build, destination)
        provenance_log = _write_provenance_warnings(build.provenance_warnings)
        message = (
            f"Provenance warnings: {len(build.provenance_warnings)}; "
            f"details: {provenance_log}"
        )
        logger.info(message) if args.log_enabled else print(message)
        if args.log_enabled:
            logger.info("Prepared-page JSON written: file=%s page=%d output=%s", pdf.name, args.page, output)
        else:
            print(output.resolve())
        return

    if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
        ingest.error(f"PDF not found: {pdf}")
    from oqm_verifier.ingest.pdf_text_mapping_check import scan_pdf
    pdf_scan = scan_pdf(pdf)
    if args.log_enabled:
        logger.info(
            "PyMuPDF scan complete: file=%s visual_regions=%d",
            pdf.name, len(pdf_scan.visual_regions),
        )
    if args.check_font_mappings:
        _report_font_mappings(
            pdf, pdf_scan.mapping_conflicts, log_enabled=args.log_enabled
        )

    from oqm_verifier.storage.database import Database
    from oqm_verifier.ingest.pipeline import process_pdf

    database = Database()
    try:
        if args.verify_existing:
            try:
                from oqm_verifier.ingest.pipeline_verification import verify_existing_pdf
            except ModuleNotFoundError as error:
                if error.name != "oqm_verifier.ingest.pipeline_verification":
                    raise
                ingest.error("Read-only verification requires the local pipeline_verification module.")
            logger.info("Starting read-only database verification: file=%s", pdf.name)
            result = verify_existing_pdf(
                pdf, database, embedding_revision=args.revision, pdf_scan=pdf_scan
            )
            logger.info("Verified existing document version: id=%s", result.document_version_id)
        else:
            logger.info("Initializing database schema for ingestion: file=%s", pdf.name)
            tables = database.initialize_schema()
            result = process_pdf(
                pdf, database, embedding_revision=args.revision, pdf_scan=pdf_scan
            )
            logger.info("Database tables ready: %s", ", ".join(tables))
    finally:
        database.close()

    if not args.verify_existing:
        if args.log_enabled:
            logger.info("Document version: %s", result.document_version_id)
        else:
            print(f"Document version: {result.document_version_id}")
        if result.review_path is not None:
            print(f"Awaiting review (PROCESSING, inactive): {result.review_path}")
        else:
            print("Reused matching active READY version.")
    if args.log_enabled:
        logger.info("Chunks: %d", result.chunk_count)
        logger.info("Formulas: %d", result.formula_count)
        logger.info("Document elements: %d", result.element_count)
    else:
        print(f"Chunks: {result.chunk_count}")
        print(f"Formulas: {result.formula_count}")
        print(f"Document elements: {result.element_count}")
    provenance_log = _write_provenance_warnings(list(result.provenance_warnings))
    message = (
        f"Provenance warnings: {len(result.provenance_warnings)}; "
        f"details: {provenance_log}"
    )
    logger.info(message) if args.log_enabled else print(message)


if __name__ == "__main__":
    main()
