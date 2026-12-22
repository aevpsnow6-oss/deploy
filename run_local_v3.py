"""Run the v3 quality appraisal locally, without ChatGPT.

Same calls as gpt_action_api._prepare_v3_job + _run_evaluation_job, reading the
DOCX from disk instead of a ChatGPT download link.

    OPENAI_API_KEY=... python run_local_v3.py PRODOC.docx [--lang en] [--criteria 1.1.1 2.1.2]
        [--model gpt-6.1-terra] [--annex budget.xlsx letter.pdf]

--annex appends supporting documents after the PRODOC text. The GPT never does
this (it takes exactly one DOCX), so a run with annexes is a different method.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import openpyxl
from openai import OpenAI

import tab1_v3_core as v3_core
from gpt_action_api import _safe_filename_stem

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # rubric path is relative


def annex_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return v3_core.extract_docx_text_from_path(path)
    if ext == ".pdf":
        return subprocess.run(["pdftotext", "-layout", path, "-"], check=True,
                              capture_output=True, text=True).stdout
    if ext == ".xlsx":
        wb = openpyxl.load_workbook(path, data_only=True)
        lines = []
        for ws in wb.worksheets:
            lines.append(f"[Hoja: {ws.title}]")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines)
    raise ValueError(f"Unsupported annex type: {path}")


parser = argparse.ArgumentParser()
parser.add_argument("docx")
parser.add_argument("--lang", default=v3_core.DEFAULT_LANG, choices=v3_core.LANGS)
parser.add_argument("--criteria", nargs="*", help="criterion IDs; omit for the full rubric")
parser.add_argument("--model", default=v3_core.MODEL, help="override the OpenAI model")
parser.add_argument("--annex", nargs="*", default=[], help="supporting docs (.docx/.pdf/.xlsx)")
parser.add_argument("--out", default=".", help="output folder for the XLSX")
args = parser.parse_args()

v3_core.MODEL = args.model  # read at call time inside evaluate_criterion
with open(args.docx, "rb") as f:
    document_text = v3_core.extract_docx_text_from_bytes(f.read())
# No own numbering: files are often already named "Anexo 3…", and a second number confuses the evidence.
for path in args.annex:
    document_text += (
        f"\n\n===== DOCUMENTO DE APOYO: {os.path.basename(path)} "
        "(documento de apoyo presentado junto al PRODOC) =====\n" + annex_text(path)
    )
criteria = v3_core.filter_rubric(v3_core.load_rubrica_v3(), None, None, args.criteria)
total = len(criteria) * v3_core.STABILITY_REPEATS
print(f"{os.path.basename(args.docx)} + {len(args.annex)} annexes: {len(document_text.split())} words, "
      f"{len(criteria)} criteria x {v3_core.STABILITY_REPEATS} = {total} calls, model {v3_core.MODEL}")

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
t0 = time.time()
results = v3_core.evaluate_criteria(
    client,
    criteria,
    document_text,
    progress_callback=lambda d, n: d % 50 == 0 and print(f"  {d}/{n} ({time.time() - t0:.0f}s)", flush=True),
    lang=args.lang,
)
suffix = "_con_anexos" if args.annex else ""
out_path = os.path.join(args.out, f"valoracion_v3_{_safe_filename_stem(args.docx)}{suffix}.xlsx")
with open(out_path, "wb") as f:
    f.write(v3_core.results_to_xlsx_bytes(results, criteria, args.lang))
summary = v3_core.summarize_results(results)
print(summary)
# ponytail: aggregate keeps one repeat's usage, so x repeats is an estimate, not a bill
for key in ("usage_prompt_tokens", "usage_cached_tokens", "usage_completion_tokens"):
    print(f"~{key}", v3_core.STABILITY_REPEATS * sum(int(r.get(key, 0) or 0) for r in results))
print(f"Wrote {os.path.abspath(out_path)} in {time.time() - t0:.0f}s")
# Any failed repeat (not only all-10 failures) makes the run untrustworthy.
sys.exit(1 if summary["repeat_error_count"] else 0)
