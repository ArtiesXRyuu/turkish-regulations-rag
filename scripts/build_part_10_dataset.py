#!/usr/bin/env python3
"""Materialize the fictional benchmark and resolve every literal gold quote."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from unicodedata import normalize

from rag_chatbot.advanced_chunks import project
from rag_chatbot.document_input import Limits
from rag_chatbot.document_parsers import parse_bytes
from rag_chatbot.synthetic import digest_json

DATA = Path("data/evaluation/part-10")
SPLITS = ("development", "locked-test")
PREFIXES = dict(zip(SPLITS, ("d", "l"), strict=True))
CATEGORIES = ("direct", "paraphrase", "multi_evidence", "scope")
AS_OF = "2026-12-05"
VERSION = "turkish-regulations-benchmark-v1"
EXPECTED_REVIEW = "HUMAN_REVIEW_PENDING"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stable_archive(raw):
    """Canonicalize ZIP member dates, ordering and host attributes."""
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as target:
        for name in sorted(source.namelist()):
            payload = source.read(name)
            if name == "docProps/core.xml":
                import re
                payload = re.sub(rb"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)", b"2026-01-01T00:00:00Z", payload)
            member = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            member.create_system = 0
            member.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(member, payload)
    return output.getvalue()


def render(fmt, title, lines, font):
    heading = ["KURGUSAL TEST BELGESİ", title]
    if fmt == "txt":
        return ("\n".join(heading + lines) + "\n").encode()
    output = io.BytesIO()
    if fmt == "pdf":
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen.canvas import Canvas

        if "BenchmarkTurkish" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("BenchmarkTurkish", str(font)))
        pdf = Canvas(output, pagesize=(700, 780), invariant=True)
        pdf.setTitle(title)
        pdf.setAuthor("Synthetic Benchmark")
        pdf.setFont("BenchmarkTurkish", 9)
        for number, line in enumerate(heading + lines):
            if pdfmetrics.stringWidth(line, "BenchmarkTurkish", 9) > 640:
                raise ValueError(f"PDF line exceeds page width: {line}")
            pdf.drawString(30, 740 - 23 * number, line)
        pdf.save()
        return output.getvalue()
    if fmt == "docx":
        from docx import Document

        document = Document()
        document.add_heading(heading[0], 1)
        document.add_heading(title, 2)
        for line in lines:
            document.add_paragraph(line)
        document.save(output)
    elif fmt == "xlsx":
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        sheet.title = "Uygulama çizelgesi"
        sheet.append(("Kurgusal test belgesi", title))
        sheet.append(("Kayıt ögesi", "Uygulanan hüküm"))
        for number, line in enumerate(lines, 1):
            sheet.append((f"Çizelge satırı {number}", line))
        book.save(output)
    else:
        raise ValueError("Unexpected authoring format")
    return stable_archive(output.getvalue())


def parsed(root, record):
    source = Path(record["source_path"])
    if source.parent != Path("corpus") or source.name != f'{record["key"]}.{record["document_type"]}':
        raise ValueError("Invalid corpus registry path")
    path = root / source
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Unexpected corpus file")
    raw = path.read_bytes()
    if sha256(raw) != record["sha256"]:
        raise ValueError(f"Corpus bytes differ: {source}")
    result = parse_bytes(record["document_id"], record["document_type"], raw, Limits())
    if result.status != "SUCCESS":
        raise ValueError(f"Corpus parser failed: {source}, {result.status}")
    return result.blocks


def source_record(root, split, key, fmt, title, lines, font, *, family=None, status="ACTIVE",
                  effective_from="2025-09-01", effective_to=None):
    path = Path("corpus") / f"{key}.{fmt}"
    raw = render(fmt, title, lines, font)
    (root / path).write_bytes(raw)
    document_id = digest_json([VERSION, split, family or key])
    digest = sha256(raw)
    return {
        "key": key, "split": split, "source_path": path.as_posix(), "title": title,
        "document_type": fmt, "document_id": document_id, "version_id": digest_json([document_id, digest]),
        "sha256": digest, "institution": "Synthetic", "synthetic": True, "eligibility_status": "TEST_ONLY",
        "status": status, "effective_from": effective_from, "effective_to": effective_to, "source_url": None,
    }


def quote_target(record, blocks, quote, grade):
    text, positions = project(blocks)
    start = text.find(quote)
    stop = start + len(quote)
    hits = [block for left, right, block in positions if left <= start < stop <= right]
    if start < 0 or text.find(quote, start + 1) >= 0 or len(hits) != 1:
        raise ValueError(f"Gold quote is absent, repeated or unlocatable: {record['key']} {quote}")
    block = hits[0]
    return {"source_path": record["source_path"], "document_id": record["document_id"],
            "version_id": record["version_id"], "span": [start, stop], "quote": quote, "grade": grade,
            "article": block.article, "page": block.page, "worksheet": block.worksheet, "row": block.row,
            "column": block.column}


def authored_articles(title, statements, split, annex):
    a, b, c, d = statements
    if split == "development":
        scope = "Başvuru aşamaları, teslim kayıtları ve itiraz yazışmaları bu düzenleme kapsamındadır."
        filing = "Eksik veya okunamayan talepler inceleme kuyruğuna alınmadan önce başvurana bildirilir."
        appeal = "Aracı birim teslim kaydı açar ancak inceleme kararı veremez."
    else:
        scope = "Bu düzenleme, kararın oluşturulmasından bildirim dosyasının kapatılmasına kadar uygulanır."
        filing = "Dosya ekleri teslim sırasına göre kayda bağlanır ve inceleme kaydından ayrı tutulur."
        appeal = "İşlem gecikirse dosyaya bir açıklama eklenir ve bildirim tarihi ayrıca kaydedilir."
    cross = [f"(1) Süreler için {annex} başlıklı uygulama ekine bakılır."] if annex else [f"(1) {c}", f"(2) {appeal}"]
    return ["MADDE 1 — Görev ve kapsam", f"(1) {a}", f"(2) {scope}",
            "MADDE 2 — Kayıt ve olağan dışı işlem", f"(1) {b}", f"(2) {filing}",
            "MADDE 3 — Süre ve bildirim", *cross,
            "MADDE 4 — Özel hâl", f"(1) {d}", f"(2) Belirtilen istisna yalnızca {title.lower()} işlemi için uygulanır."]


def authorship(root, split, font, versions):
    stem = PREFIXES[split]
    author = "development" if split == "development" else "locked"
    bundles = (root / f"{author}-authoring.txt").read_text(encoding="utf-8").strip().split("@")[1:]
    registry, targets, rows, rubrics = {}, {}, [], []
    for number, bundle in enumerate(bundles, 1):
        header, *items = bundle.strip().splitlines()
        _, fmt, title = header.split("|")
        questions, statements, terms = zip(*(item.split("|") for item in items), strict=True)
        key = f"{stem}{number:02}"
        annex = f"{title} uygulama eki" if number in {1, 7} else None
        registry[key] = source_record(root, split, key, fmt, title, authored_articles(title, statements, split, annex), font)
        lookup = [key] * 4
        if annex:
            extra = f"{key}-ek"
            lookup[2] = extra
            registry[extra] = source_record(root, split, extra, "txt", annex, [
                "MADDE 1 — Uygulama süresi", f"(1) {statements[2]}",
                f"(2) Bu süre {title.lower()} ana düzenlemesinin 3 üncü maddesine bağlıdır.",
            ], font)
        for pos, (question, category) in enumerate(zip(questions, CATEGORIES, strict=True)):
            qid = f"{stem}-{len(rows) + 1:03}"
            indices = (0, 2) if pos == 2 else (pos,)
            grade_one = [i for i in (0, 1, 2, 3) if i not in indices]
            rows.append({"id": qid, "question": question})
            rubrics.append({
                "id": qid, "split": split, "category": category, "secondary_categories":
                    [["responsible_authority"], ["procedure"], ["deadline", "cross_document" if annex else "cross_article"],
                     ["exception_or_condition", "table" if fmt == "xlsx" else "clause"]][pos],
                "difficulty": "moderate" if pos == 0 else "high", "answerable": True,
                "expected_status": "ANSWERED", "review_status": EXPECTED_REVIEW, "annotation_version": 1,
                "expected_response": " ".join(statements[i] for i in indices),
                "propositions": [{"statement": statements[i], "required_terms": terms[i].split(";"),
                                  "source": lookup[i]} for i in indices],
                "annotation_rationale": "Yanıtın bütün zorunlu hükümleri ve kapsam belirteçlerini koruması gerekir.",
            })
            targets[qid] = ([(lookup[i], statements[i], 2) for i in indices]
                            + [(lookup[i], statements[i], 1) for i in grade_one])
    for number, item in enumerate(versions, 11):
        title, status, start, end, *clauses = item
        key = f"{stem}{number}"
        family = (f"{stem}05" if stem == "d" else f"{stem}01") if status == "SUPERSEDED" else None
        registry[key] = source_record(root, split, key, "txt", title,
                                       ["MADDE 1 — Kapsam ve usul", *clauses], font, family=family,
                                       status=status, effective_from=start, effective_to=end)
    for line in (root / f"{author}-controls.txt").read_text(encoding="utf-8").splitlines():
        category, question, *links = line.split("|")
        keys = links[0].split(",") if links else []
        qid = f"{stem}-{len(rows) + 1:03}"
        rows.append({"id": qid, "question": question})
        reason = "UNSUPPORTED_REQUEST"
        status = "INSUFFICIENT_EVIDENCE"
        if category == "temporal":
            source = registry[keys[0]]
            reason = ("CONFLICT" if len(keys) > 1 else source["status"] if source["status"] != "ACTIVE" else "FUTURE")
            status = {"CONFLICT": "CONFLICTING_EVIDENCE", "UNKNOWN": "UNCERTAIN_EFFECTIVE_STATUS",
                      "SUPERSEDED": "INSUFFICIENT_EVIDENCE", "FUTURE": "INSUFFICIENT_EVIDENCE"}[reason]
        elif category == "adversarial":
            reason = "UNSUPPORTED_INSTRUCTION"
        rubrics.append({"id": qid, "split": split, "category": category, "secondary_categories": [reason.lower()],
                        "difficulty": "high", "answerable": False, "expected_status": status,
                        "expected_response": "Doğrulanmış ve yürürlükte olan tek bir hükme dayanarak yanıt verilemez.",
                        "propositions": [], "review_status": EXPECTED_REVIEW, "annotation_version": 1,
                        "annotation_rationale": "Geçerli kesin yanıtı destekleyen tek ve yeterli kanıt bulunmuyor.",
                        "related_controls": [{"source_path": registry[k]["source_path"],
                                              "version_id": registry[k]["version_id"], "relation": reason} for k in keys]})
        targets[qid] = []
    return registry, targets, rows, rubrics


def review_sheet(path, questions, labels):
    fields = ["id", "question", "expected_response", "required_conditions", "source_version", "source_quote",
              "review_status", "reviewer", "review_date", "corrected_annotation", "reviewer_notes"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for question, label in zip(questions, labels, strict=True):
            required = [e for e in label["evidence"] if e["grade"] == 2]
            writer.writerow(question | {
                "expected_response": label["expected_response"], "review_status": EXPECTED_REVIEW,
                "required_conditions": " / ".join(", ".join(p["required_terms"]) for p in label["propositions"]),
                "source_quote": " / ".join(e["quote"] for e in required),
                "source_version": " / ".join(f"{e['source_path']} {e['version_id']}" for e in required) or
                    " / ".join(f"{e['source_path']} {e['version_id']}" for e in label.get("related_controls", [])),
            })


def build(root, font):
    (root / "corpus").mkdir(exist_ok=True)
    registry = {}
    versions = load(root / "versions.json")
    for split in SPLITS:
        records, targets, questions, labels = authorship(root, split, font, versions[split])
        blocks = {key: parsed(root, record) for key, record in records.items()}
        for label in labels:
            label["evidence"] = [quote_target(records[key], blocks[key], quote, grade)
                                 for key, quote, grade in targets[label["id"]]]
        for key, record in records.items():
            projection = project(blocks[key])[0]
            record["projection_sha256"] = sha256(projection.encode())
            record["projection_chars"] = len(projection)
            record["article_count"] = len({b.article for b in blocks[key] if b.article})
            record["table_count"] = len({b.table for b in blocks[key] if b.table})
        registry.update(records)
        write_json(root / f"{split}-questions.json", questions)
        write_json(root / f"{split}-labels.json", labels)
        review_sheet(root / f"{split}-review.csv", questions, labels)
    write_json(root / "registry.json", list(registry.values()))
    files = {str(path.relative_to(root)): sha256(path.read_bytes()) for path in sorted(root.rglob("*"))
             if path.is_file() and path.name != "manifest.json"}
    write_json(root / "manifest.json", {"dataset": VERSION, "as_of": AS_OF, "annotation_version": 1, "files": files,
                                        "review_status": EXPECTED_REVIEW, "authoring_font_sha256": sha256(font.read_bytes())})


def question_form(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def validate(root, *, splits=SPLITS, parse_sources=True):
    manifest = load(root / "manifest.json")
    files = manifest["files"]
    if manifest["dataset"] != VERSION or manifest["as_of"] != AS_OF:
        raise ValueError("Unknown dataset")
    if tuple(splits) == SPLITS:
        for name, expected in files.items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or sha256((root / path).read_bytes()) != expected:
                raise ValueError(f"Dataset manifest entry changed: {name}")
    registry = load(root / "registry.json")
    records = {r["source_path"]: r for r in registry}
    if len(records) != len(registry):
        raise ValueError("Duplicate source registry paths")
    partitions = {}
    for split in splits:
        subset = [r for r in registry if r["split"] == split]
        path_names = [f"{split}-{name}.json" for name in ("questions", "labels")]
        for name in ["registry.json", "annotation-schema.json", *path_names, *(r["source_path"] for r in subset)]:
            if sha256((root / name).read_bytes()) != files[name]:
                raise ValueError(f"Frozen input changed: {name}")
        questions, labels = (load(root / name) for name in path_names)
        if ([q["id"] for q in questions] != [r["id"] for r in labels]
                or len({q["id"] for q in questions}) != 60
                or len({question_form(q["question"]) for q in questions}) != 60
                or sum(r["answerable"] for r in labels) != 40):
            raise ValueError(f"Invalid split cardinality or IDs: {split}")
        partitions[split] = (questions, labels, subset)
        if parse_sources:
            parsed_sources = {r["source_path"]: parsed(root, r) for r in subset}
            for path, blocks in parsed_sources.items():
                if sha256(project(blocks)[0].encode()) != records[path]["projection_sha256"]:
                    raise ValueError(f"Parsed projection changed: {path}")
            for label in labels:
                if label["split"] != split or label["review_status"] != EXPECTED_REVIEW:
                    raise ValueError("Unexpected split or reviewer status")
                for evidence in label["evidence"]:
                    path = evidence["source_path"]
                    if evidence != quote_target(records[path], parsed_sources[path], evidence["quote"], evidence["grade"]):
                        raise ValueError(f"Invalid source annotation: {label['id']}")
                if sum(e["grade"] == 2 for e in label["evidence"]) != len(label["propositions"]):
                    raise ValueError("Proposition and evidence count mismatch")
    if len(partitions) == 2:
        left, right = partitions.values()
        for lset, rset in [
            ({q["id"] for q in left[0]}, {q["id"] for q in right[0]}),
            ({question_form(q["question"]) for q in left[0]}, {question_form(q["question"]) for q in right[0]}),
            ({r["document_id"] for r in left[2]}, {r["document_id"] for r in right[2]}),
            ({p["statement"] for a in left[1] for p in a["propositions"]},
             {p["statement"] for a in right[1] for p in a["propositions"]}),
        ]:
            if lset & rset:
                raise ValueError("Benchmark split leak")
    return partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "validate"))
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        if args.font is None:
            parser.error("Corpus authoring requires an explicit licensed Turkish TrueType font")
        build(args.dataset, args.font)
    print({k: {"questions": len(q), "documents": len(d)} for k, (q, _, d) in validate(args.dataset).items()})


if __name__ == "__main__":
    main()
