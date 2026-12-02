"""Generate the sample corpus for demos and evaluation.

Deterministic: the same corpus every run, so evaluation numbers are
reproducible and a change in the metrics means a change in the code.

The corpus is built to be *hard*, because a benchmark everything scores 1.0 on
measures nothing. Three properties do that work:

1. **Near-duplicate distractors.** Three vendor agreements with the same
   clause structure and different numbers; two editions of the same handbook
   with different entitlements. Retrieving "a monthly fee" is easy; retrieving
   the fee from the *Harrow* agreement rather than the *Castellan* one is the
   actual task.
2. **Volume.** Filler documents - project reports, meeting notes - provide the
   realistic noise that a 4-document corpus cannot. Without them every query
   has only a handful of things it could possibly match.
3. **Mixed query surfaces.** Some facts are reachable only by an exact token
   (an employee id, a percentage), others only by paraphrase. That is what
   makes the lexical/semantic comparison informative rather than rigged.

Usage:  python -m scripts.make_sample_docs
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "evaluation" / "datasets" / "sample_documents"


# --------------------------------------------------------------- handbooks

def handbook_pages(year: int, leave_days: int, director_notice: int, sick_days: int,
                   week_hours: str, start: str, end: str, carry: int,
                   receipt_limit: int, probation_notice: int, staff_notice: int) -> list:
    return [
        (
            f"Northwind Trading - Employee Handbook {year}",
            [
                "1. Introduction",
                f"This handbook sets out the terms of employment for all permanent staff "
                f"at Northwind Trading Ltd. It takes effect on 1 January {year} and replaces "
                f"the {year - 1} edition.",
                "2. Working Hours",
                f"Standard working hours are {start} to {end}, Monday to Friday, with a "
                f"one-hour unpaid lunch break. The standard working week is {week_hours} hours.",
                "Employees may request flexible start times between 08:00 and 10:00 with "
                "the written approval of their line manager.",
            ],
        ),
        (
            f"Leave and Absence {year}",
            [
                "3. Annual Leave",
                f"All permanent employees are entitled to {leave_days} days of paid annual "
                f"leave per calendar year, in addition to public holidays.",
                "Leave requests must be submitted at least 14 days in advance through the "
                "HR portal. Requests during the December closing period require 30 days notice.",
                "3.1 Carry Over",
                f"A maximum of {carry} unused annual leave days may be carried into the "
                f"following calendar year. Days beyond that limit are forfeited on 31 December.",
                "4. Sick Leave",
                f"Employees are entitled to {sick_days} days of paid sick leave per year. A "
                f"medical certificate is required for any absence exceeding 3 consecutive days.",
            ],
        ),
        (
            f"Termination and Notice {year}",
            [
                "5. Notice Period",
                f"During the probation period of 6 months, either party may terminate the "
                f"contract with {probation_notice} days written notice.",
                f"After successful completion of probation, the standard notice period is "
                f"{staff_notice} days for all staff below director level, and "
                f"{director_notice} days for directors.",
                "5.1 Early Termination Penalty",
                "Early termination of a fixed-term contract by the employee before its end "
                "date incurs a penalty equal to one month of gross salary.",
                "6. Expenses",
                f"Travel expenses are reimbursed within 30 days of a claim being submitted. "
                f"Receipts are mandatory for any claim above {receipt_limit} euros.",
            ],
        ),
    ]


HANDBOOK_2026 = handbook_pages(2026, 25, 90, 10, "37.5", "09:00", "17:30", 5, 50, 7, 30)
# Distractor: same structure, every number different.
HANDBOOK_2025 = handbook_pages(2025, 22, 60, 8, "40", "08:30", "17:00", 3, 35, 14, 45)


# ---------------------------------------------------------------- vendors

def vendor_contract(supplier: str, country: str, signed: str, start: str, months: int,
                    fee: str, payment_days: int, notice_days: int, early_months: str,
                    sla: str, credit: str, liability_months: int) -> str:
    return f"""\
SERVICE AGREEMENT - {supplier.upper()}

1. Parties
This agreement is made between Northwind Trading Ltd (the Client) and {supplier}
{country} (the Supplier) on {signed}.

2. Term
The initial term is {months} months from the commencement date of {start}.

3. Charges
The Client shall pay a fixed monthly fee of {fee} euros, invoiced in arrears.
Invoices are payable within {payment_days} days of receipt.

4. Early Termination
Either party may terminate this agreement for convenience on {notice_days} days
written notice. Termination by the Client before month 12 incurs an early
termination charge of {early_months} months of fees.

5. Service Levels
The Supplier shall maintain a delivery success rate of at least {sla} percent,
measured monthly. Failure to meet this level for two consecutive months entitles
the Client to a service credit of {credit} percent of the monthly fee.

6. Liability
The Supplier's total liability under this agreement is capped at the total
charges paid in the preceding {liability_months} months.
"""


VENDORS = {
    "vendor-agreement-harrow": vendor_contract(
        "Harrow Logistics", "SA", "15 February 2026", "1 March 2026", 24,
        "18,500", 45, 90, "three", "98.5", "10", 12),
    "vendor-agreement-castellan": vendor_contract(
        "Castellan Freight", "GmbH", "3 April 2026", "1 May 2026", 36,
        "22,750", 30, 60, "two", "99.2", "15", 6),
    "vendor-agreement-pellworth": vendor_contract(
        "Pellworth Haulage", "BV", "20 January 2026", "1 February 2026", 12,
        "9,400", 60, 30, "one", "97.0", "5", 24),
}


# ----------------------------------------------------------------- people

_PEOPLE = [
    ("E-1001", "Eleanor Voss", "Finance", "Finance Director", "2021-03-01", 96000, "permanent"),
    ("E-1002", "Marcus Ilunga", "Engineering", "Senior Engineer", "2022-07-15", 72000, "permanent"),
    ("E-1003", "Priya Raman", "Engineering", "Engineering Manager", "2020-01-06", 84000, "permanent"),
    ("E-1004", "Tomas Berg", "Logistics", "Operations Analyst", "2024-09-02", 48000, "fixed-term"),
    ("E-1005", "Sofia Marchetti", "Legal", "Legal Counsel", "2023-04-17", 78000, "permanent"),
    ("E-1006", "Daniel Okafor", "Engineering", "Software Engineer", "2025-02-10", 61000, "fixed-term"),
    ("E-1007", "Hannah Lindqvist", "Finance", "Financial Analyst", "2023-11-06", 54000, "permanent"),
    ("E-1008", "Yusuf Demir", "Logistics", "Warehouse Supervisor", "2022-05-23", 45000, "permanent"),
    ("E-1009", "Clara Beaumont", "Marketing", "Marketing Lead", "2021-09-13", 67000, "permanent"),
    ("E-1010", "Rajesh Pillai", "Engineering", "Platform Engineer", "2024-01-15", 69000, "permanent"),
    ("E-1011", "Noor Haddad", "Legal", "Contracts Manager", "2023-06-05", 71000, "permanent"),
    ("E-1012", "Peter Novak", "Logistics", "Fleet Coordinator", "2025-03-24", 43000, "fixed-term"),
    ("E-1013", "Amara Nwosu", "Finance", "Payroll Specialist", "2022-02-14", 51000, "permanent"),
    ("E-1014", "Lukas Meyer", "Engineering", "QA Engineer", "2024-07-08", 58000, "permanent"),
    ("E-1015", "Beatriz Alves", "Marketing", "Content Strategist", "2025-05-19", 52000, "fixed-term"),
    ("E-1016", "Jonas Virtanen", "Operations", "Operations Director", "2019-04-01", 101000, "permanent"),
    ("E-1017", "Mei Tanaka", "Engineering", "Data Engineer", "2023-08-21", 74000, "permanent"),
    ("E-1018", "Oliver Grant", "Finance", "Treasury Analyst", "2024-10-07", 56000, "permanent"),
    ("E-1019", "Fatima Zahra", "Legal", "Compliance Officer", "2022-12-12", 69000, "permanent"),
    ("E-1020", "Henrik Dahl", "Operations", "Process Analyst", "2025-01-27", 49000, "fixed-term"),
]


def headcount_csv() -> str:
    lines = ["employee_id,name,department,role,start_date,annual_salary_eur,contract_type"]
    for row in _PEOPLE:
        lines.append(",".join(str(value) for value in row))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- policies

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

### Device Security
Company laptops must have full-disk encryption enabled. Lost or stolen devices
must be reported immediately so they can be remotely wiped.
"""

RETENTION_POLICY = """\
## Data Retention Policy

### Scope
This policy covers all records created or received by Northwind Trading Ltd,
in any format.

### Retention Periods
Employee records are retained for 7 years after the end of employment.
Financial records are retained for 10 years from the end of the tax year.
Supplier contracts are retained for 6 years after expiry.
Marketing analytics are retained for 2 years.

### Deletion
Records past their retention period are deleted in the quarterly purge, which
runs on the first working day of each quarter. Deletion requests from data
subjects are actioned within 30 days.
"""

TRAVEL_POLICY = """\
## Travel Policy

### Booking
All travel must be booked through the corporate travel portal at least 14 days
before departure. Bookings inside 14 days require director approval.

### Accommodation
The nightly accommodation cap is 180 euros in major cities and 120 euros
elsewhere. Anything above the cap needs written pre-approval.

### Transport
Economy class is standard for flights under 6 hours. Business class is
permitted for flights over 6 hours with director approval.
Rail travel should be chosen over air travel where the journey is under 4 hours.

### Per Diem
The daily meal allowance is 55 euros for international travel and 35 euros
for domestic travel.
"""

IT_POLICY = """\
## Acceptable Use Policy

### Company Equipment
Company laptops and phones are provided for business use. Incidental personal
use is permitted provided it does not interfere with work.

### Software Installation
Employees may not install unapproved software. Requests go through the IT
service desk and are reviewed within 2 working days.

### Passwords
Passwords must be at least 14 characters. Password reuse across company and
personal accounts is prohibited. The company password manager is mandatory.

### Remote Access
Remote access to internal systems requires the company VPN. Public Wi-Fi may
only be used with the VPN active.
"""

ONBOARDING = """\
## New Starter Onboarding

### Before Day One
IT provisions the laptop and accounts at least 3 working days before the start
date. The line manager prepares a 30-day plan.

### Day One
The new starter completes the security induction and signs the acceptable use
policy. HR confirms bank details and emergency contacts.

### First Week
Mandatory training covers information security, data protection and health and
safety. The probation review is scheduled for month 5.

### Probation
The probation period is 6 months. A formal review takes place at month 3 and
month 5. Probation may be extended once by up to 3 months.
"""

PROCUREMENT = """\
## Procurement Policy

### Thresholds
Purchases under 5,000 euros require line manager approval. Purchases between
5,000 and 25,000 euros require director approval. Anything above 25,000 euros
requires board approval and a competitive tender.

### Supplier Onboarding
New suppliers must complete a due diligence questionnaire and provide proof of
insurance. Onboarding takes approximately 10 working days.

### Payment Terms
Standard payment terms are 45 days from invoice. Shorter terms require Finance
Director approval.
"""

POLICIES = {
    "security-policy": SECURITY_POLICY,
    "data-retention-policy": RETENTION_POLICY,
    "travel-policy": TRAVEL_POLICY,
    "it-acceptable-use": IT_POLICY,
    "onboarding-guide": ONBOARDING,
    "procurement-policy": PROCUREMENT,
}


# ----------------------------------------------------------------- filler

_PROJECTS = [
    ("Atlas", "warehouse management replacement", "Priya Raman", "Logistics"),
    ("Beacon", "customer portal redesign", "Clara Beaumont", "Marketing"),
    ("Cinder", "data platform migration", "Mei Tanaka", "Engineering"),
    ("Dovetail", "supplier integration programme", "Noor Haddad", "Legal"),
    ("Everest", "finance system upgrade", "Eleanor Voss", "Finance"),
    ("Fathom", "analytics warehouse", "Rajesh Pillai", "Engineering"),
    ("Girona", "European expansion", "Jonas Virtanen", "Operations"),
    ("Harbour", "fleet telemetry rollout", "Yusuf Demir", "Logistics"),
]

_QUARTERS = ["Q1 2026", "Q2 2026"]


def project_report(name: str, subject: str, lead: str, department: str, quarter: str) -> str:
    return f"""\
## Project {name} - {quarter} Status Report

### Summary
Project {name} covers the {subject}. The project is sponsored by the
{department} department and led by {lead}.

### Progress
Delivery against the {quarter} plan is broadly on track. The discovery phase
closed on schedule and the build phase is underway. Three of the five planned
milestones have been completed.

### Risks
Resourcing remains the principal risk; two roles are unfilled. Dependency on
the supplier integration work continues to be monitored weekly.

### Budget
Spend to date is within the approved envelope. No additional funding is
requested this quarter.

### Next Steps
Complete the remaining build milestones, begin user acceptance testing, and
prepare the go-live readiness review for the following quarter.
"""


def meeting_notes(name: str, lead: str, quarter: str) -> str:
    return f"""\
## Project {name} - Steering Meeting Notes ({quarter})

### Attendees
{lead} (project lead), representatives from Engineering, Finance and Operations.

### Decisions
The steering group approved the revised delivery plan. The scope change request
raised last month was declined on cost grounds.

### Actions
{lead} to circulate the updated timeline. Finance to confirm the forecast for
the remainder of the quarter. Engineering to confirm the test environment date.

### Discussion
The group reviewed progress against milestones and agreed that the current
approach remains appropriate. Concerns about resourcing were noted and will be
escalated if the vacant roles are not filled within six weeks.
"""


# ------------------------------------------------------------------ output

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


def write_pdf(path: Path, pages: list) -> None:
    import fitz

    document = fitz.open()
    for title, paragraphs in pages:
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


def write_docx(path: Path, body: str) -> None:
    import docx

    document = docx.Document()
    lines = body.strip().split("\n")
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
    for existing in OUT_DIR.iterdir():
        if existing.is_file():
            existing.unlink()

    for name, body in POLICIES.items():
        (OUT_DIR / f"{name}.md").write_text(body, encoding="utf-8")

    (OUT_DIR / "headcount.csv").write_text(headcount_csv(), encoding="utf-8")

    for index, (name, subject, lead, department) in enumerate(_PROJECTS):
        quarter = _QUARTERS[index % len(_QUARTERS)]
        (OUT_DIR / f"project-{name.lower()}-status.md").write_text(
            project_report(name, subject, lead, department, quarter), encoding="utf-8"
        )
        if index % 2 == 0:
            (OUT_DIR / f"project-{name.lower()}-steering.md").write_text(
                meeting_notes(name, lead, quarter), encoding="utf-8"
            )

    try:
        write_pdf(OUT_DIR / "employee-handbook-2026.pdf", HANDBOOK_2026)
        write_pdf(OUT_DIR / "employee-handbook-2025.pdf", HANDBOOK_2025)
    except ImportError:
        print("PyMuPDF not installed - skipping PDF samples.", file=sys.stderr)

    try:
        for name, body in VENDORS.items():
            write_docx(OUT_DIR / f"{name}.docx", body)
    except ImportError:
        print("python-docx not installed - skipping DOCX samples.", file=sys.stderr)

    files = sorted(OUT_DIR.iterdir())
    print(f"Wrote {len(files)} documents to {OUT_DIR}")
    total = 0
    for file in files:
        size = file.stat().st_size
        total += size
        print(f"  {file.name:42} {size:>8,} bytes")
    print(f"  {'TOTAL':42} {total:>8,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
