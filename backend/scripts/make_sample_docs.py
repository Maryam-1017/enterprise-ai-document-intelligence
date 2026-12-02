"""Generate sample documents for demos and evaluation.

Writes a small, self-consistent corpus to evaluation/datasets/sample_documents/:
a multi-page PDF, a DOCX, a CSV and plain text. The content is invented but
internally consistent, so the evaluation question set has verifiable answers.

Usage:  python -m scripts.make_sample_docs
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "evaluation" / "datasets" / "sample_documents"

HANDBOOK_PAGES = [
    (
        "Northwind Trading - Employee Handbook 2026",
        [
            "1. Introduction",
            "This handbook sets out the terms of employment for all permanent staff "
            "at Northwind Trading Ltd. It takes effect on 1 January 2026 and replaces "
            "the 2025 edition.",
            "2. Working Hours",
            "Standard working hours are 09:00 to 17:30, Monday to Friday, with a "
            "one-hour unpaid lunch break. The standard working week is 37.5 hours.",
            "Employees may request flexible start times between 08:00 and 10:00 with "
            "the written approval of their line manager.",
        ],
    ),
    (
        "Leave and Absence",
        [
            "3. Annual Leave",
            "All permanent employees are entitled to 25 days of paid annual leave per "
            "calendar year, in addition to public holidays.",
            "Leave requests must be submitted at least 14 days in advance through the "
            "HR portal. Requests during the December closing period require 30 days notice.",
            "3.1 Carry Over",
            "A maximum of 5 unused annual leave days may be carried into the following "
            "calendar year. Days beyond that limit are forfeited on 31 December.",
            "4. Sick Leave",
            "Employees are entitled to 10 days of paid sick leave per year. A medical "
            "certificate is required for any absence exceeding 3 consecutive days.",
        ],
    ),
    (
        "Termination and Notice",
        [
            "5. Notice Period",
            "During the probation period of 6 months, either party may terminate the "
            "contract with 7 days written notice.",
            "After successful completion of probation, the standard notice period is "
            "30 days for all staff below director level, and 90 days for directors.",
            "5.1 Early Termination Penalty",
            "Early termination of a fixed-term contract by the employee before its end "
            "date incurs a penalty equal to one month of gross salary.",
            "6. Expenses",
            "Travel expenses are reimbursed within 30 days of a claim being submitted. "
            "Receipts are mandatory for any claim above 50 euros.",
        ],
    ),
]

VENDOR_CONTRACT = """\
SERVICE AGREEMENT - HARROW LOGISTICS

1. Parties
This agreement is made between Northwind Trading Ltd (the Client) and Harrow
Logistics SA (the Supplier) on 15 February 2026.

2. Term
The initial term is 24 months from the commencement date of 1 March 2026.

3. Charges
The Client shall pay a fixed monthly fee of 18,500 euros, invoiced in arrears.
Invoices are payable within 45 days of receipt.

4. Early Termination
Either party may terminate this agreement for convenience on 90 days written
notice. Termination by the Client before month 12 incurs an early termination
charge of three months of fees.

5. Service Levels
The Supplier shall maintain a delivery success rate of at least 98.5 percent,
measured monthly. Failure to meet this level for two consecutive months entitles
the Client to a service credit of 10 percent of the monthly fee.

6. Liability
The Supplier's total liability under this agreement is capped at the total
charges paid in the preceding 12 months.
"""

HEADCOUNT_CSV = """\
employee_id,name,department,role,start_date,annual_salary_eur,contract_type
E-1001,Eleanor Voss,Finance,Finance Director,2021-03-01,96000,permanent
E-1002,Marcus Ilunga,Engineering,Senior Engineer,2022-07-15,72000,permanent
E-1003,Priya Raman,Engineering,Engineering Manager,2020-01-06,84000,permanent
E-1004,Tomas Berg,Logistics,Operations Analyst,2024-09-02,48000,fixed-term
E-1005,Sofia Marchetti,Legal,Legal Counsel,2023-04-17,78000,permanent
E-1006,Daniel Okafor,Engineering,Software Engineer,2025-02-10,61000,fixed-term
"""

SECURITY_POLICY = """\
## Information Security Policy

### Access Control
All systems require multi-factor authentication. Access is granted on a
least-privilege basis and reviewed every 90 days.

### Data Classification
Documents are classified as Public, Internal, Confidential or Restricted.
Confidential documents may not be shared outside the organization without
written approval from the Legal department.

### Incident Response
Suspected security incidents must be reported to the security team within
24 hours of discovery. The security team acknowledges reports within 4 hours.

### Retention
Employee records are retained for 7 years after the end of employment.
Financial records are retained for 10 years.
"""


def write_pdf(path: Path) -> None:
    import fitz

    document = fitz.open()
    for title, paragraphs in HANDBOOK_PAGES:
        page = document.new_page()
        y = 72
        page.insert_text((72, y), title, fontsize=16, fontname="helv")
        y += 32
        for paragraph in paragraphs:
            is_heading = paragraph[0].isdigit() and "." in paragraph[:4]
            size = 12 if is_heading else 10.5
            font = "hebo" if is_heading else "helv"
            for line in _wrap(paragraph, 88):
                page.insert_text((72, y), line, fontsize=size, fontname=font)
                y += size + 4
            y += 8
    document.save(path)
    document.close()


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if sum(len(w) + 1 for w in current) + len(word) > width and current:
            lines.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def write_docx(path: Path) -> None:
    import docx

    document = docx.Document()
    lines = VENDOR_CONTRACT.strip().split("\n")
    document.add_heading(lines[0], level=1)
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        if line[0].isdigit() and line[1:2] == ".":
            document.add_heading(line, level=2)
        else:
            document.add_paragraph(line)
    document.save(path)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    (OUT_DIR / "security-policy.md").write_text(SECURITY_POLICY, encoding="utf-8")
    (OUT_DIR / "headcount.csv").write_text(HEADCOUNT_CSV, encoding="utf-8")

    try:
        write_pdf(OUT_DIR / "employee-handbook-2026.pdf")
    except ImportError:
        print("PyMuPDF not installed - skipping the PDF sample.", file=sys.stderr)

    try:
        write_docx(OUT_DIR / "vendor-agreement-harrow.docx")
    except ImportError:
        print("python-docx not installed - skipping the DOCX sample.", file=sys.stderr)

    print(f"Sample documents written to {OUT_DIR}")
    for file in sorted(OUT_DIR.iterdir()):
        print(f"  {file.name:38} {file.stat().st_size:>8,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
