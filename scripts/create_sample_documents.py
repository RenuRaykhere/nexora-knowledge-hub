"""Generate the fictional Nexora Technologies knowledge base used for demos, tests and evaluation.

Each PDF is defined page by page so that facts land on known page numbers
(evaluation/datasets/eval_questions.json relies on this).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DISCLAIMER = (
    "FICTIONAL DOCUMENT - Nexora Technologies is a fictional company. This document was generated for "
    "demonstration and testing of the Nexora Knowledge Hub. It is not legal, tax or employment guidance."
)

Page = list[tuple[str, str]]  # (kind, text) where kind is "h1", "h2" or "p"

LEAVE_POLICY: list[Page] = [
    [
        ("h1", "Nexora Technologies - Leave Policy"),
        ("p", "Policy owner: Human Resources. Document reference: HR-POL-004. Version 3.0. "
              "Effective date: 1 April 2025. Approved by: Chief People Officer."),
        ("h2", "1. Purpose and Scope"),
        ("p", "This policy defines the types of leave available to employees of Nexora Technologies, how leave "
              "is accrued, and how leave is requested and approved. It applies to all full-time employees on the "
              "Nexora payroll in India. Contractors, interns and consultants are covered by the terms of their "
              "individual agreements and are not covered by this policy."),
        ("h2", "2. Revision Notice"),
        ("p", "Version 3.0 replaces Section 6 (Leave) of the HR Handbook 2024 edition. In particular, the annual "
              "leave carry-forward limit has been reduced from 8 days to 5 days with effect from 1 April 2025. "
              "Where the HR Handbook and this Leave Policy differ, this Leave Policy prevails."),
    ],
    [
        ("h2", "3. Annual Leave Entitlement"),
        ("p", "Eligible full-time employees receive 18 days of annual paid leave per calendar year "
              "(1 January to 31 December). Annual leave accrues at 1.5 days for each completed month of service."),
        ("p", "Employees who join part-way through the year receive a pro-rated entitlement based on the number "
              "of complete months remaining in the calendar year. For example, an employee who joins on 1 July "
              "receives 9 days of annual leave for that year."),
        ("p", "Employees on probation accrue annual leave from their joining date but may only apply for it after "
              "completing three months of service, except in the case of a documented family emergency approved "
              "by the HR Business Partner."),
        ("p", "Annual leave must be requested at least 5 working days in advance through NexPortal. Requests of "
              "more than 10 consecutive working days require approval from both the reporting manager and the "
              "department head."),
    ],
    [
        ("h2", "4. Carry-Forward of Unused Annual Leave"),
        ("p", "Employees can carry forward up to 5 unused annual leave days into the next calendar year. "
              "Carried-forward days must be used by 31 March of the following year; any carried-forward days not "
              "used by that date lapse automatically and are not paid out."),
        ("p", "Exception: employees whose leave was cancelled by the company because of a documented business "
              "need (for example, a production incident or a client go-live) may carry forward up to 3 additional "
              "days, subject to written approval from the department head. Such approvals must be recorded in "
              "NexPortal before 31 December."),
        ("h2", "5. Leave Encashment"),
        ("p", "Unused annual leave is not encashed during employment. On resignation or retirement, a maximum of "
              "10 days of accrued but unused annual leave is paid out at the employee's basic salary rate. Leave "
              "encashment does not apply to employees terminated for misconduct."),
    ],
    [
        ("h2", "6. Other Leave Types"),
        ("p", "Sick leave: 10 days per calendar year. A medical certificate is required for sick leave of more "
              "than 2 consecutive days. Unused sick leave does not carry forward."),
        ("p", "Casual leave: 6 days per calendar year, for personal matters at short notice. Casual leave cannot be "
              "combined with annual leave to extend a holiday beyond 5 consecutive working days."),
        ("p", "Maternity leave: 26 weeks of paid leave for employees who have worked at least 80 days in the 12 "
              "months preceding the expected delivery date. Paternity leave: 10 working days of paid leave, to be "
              "taken within 3 months of the child's birth or adoption."),
        ("p", "Bereavement leave: 3 working days of paid leave on the death of an immediate family member "
              "(spouse, child, parent, sibling or parent-in-law)."),
        ("p", "Public holidays: Nexora observes 12 public holidays per year. The holiday calendar for each office "
              "location is published on NexPortal in December for the following year."),
    ],
    [
        ("h2", "7. Leave Without Pay"),
        ("p", "Leave without pay (LWP) may be granted for up to 30 days in a calendar year once all paid leave "
              "balances are exhausted. LWP requires approval from the HR Business Partner."),
        ("h2", "8. Contact"),
        ("p", "Questions about this policy should be raised with the HR Helpdesk at hr-helpdesk@nexora.example or "
              "through the Leave category in NexPortal."),
    ],
]

HR_HANDBOOK: list[Page] = [
    [
        ("h1", "Nexora Technologies - HR Handbook (2024 Edition)"),
        ("p", "Document reference: HR-HB-2024. Effective date: 1 January 2024. Owner: Human Resources."),
        ("h2", "1. About This Handbook"),
        ("p", "The HR Handbook summarises the employment practices of Nexora Technologies. Detailed policies "
              "published separately (such as the Leave Policy, Travel and Expense Policy and Work From Home Policy) "
              "take precedence over this summary where they are more recent."),
        ("h2", "2. Working Hours"),
        ("p", "The standard working week is Monday to Friday, 40 hours per week. Core collaboration hours are "
              "11:00 to 16:00 IST, during which employees are expected to be available for meetings."),
    ],
    [
        ("h2", "3. Probation and Confirmation"),
        ("p", "All new employees serve a probation period of 6 months. The reporting manager completes a "
              "confirmation review in the final month of probation. Probation may be extended once by up to 3 "
              "months if performance expectations are not met."),
        ("h2", "4. Attendance"),
        ("p", "Employees record attendance in NexPortal each working day. Three or more unrecorded working days "
              "in a calendar month are treated as unauthorised absence and are reviewed by HR."),
        ("h2", "5. Payroll"),
        ("p", "Salaries are credited on the last working day of each month. Payslips are available in NexPortal "
              "under My Pay."),
    ],
    [
        ("h2", "6. Leave (summary)"),
        ("p", "Employees receive 18 days of annual paid leave per calendar year. Unused annual leave of up to 8 "
              "days may be carried forward into the next calendar year. Refer to the Leave Policy for sick, "
              "casual, parental and bereavement leave."),
        ("h2", "7. Performance Reviews"),
        ("p", "Nexora runs an annual performance review in April and a mid-year check-in in October. Ratings are "
              "on a five-point scale and are calibrated by department leadership."),
        ("h2", "8. Grievances"),
        ("p", "Employees may raise a grievance with their HR Business Partner. Grievances are acknowledged within "
              "2 working days and resolved or escalated within 15 working days."),
    ],
]

TRAVEL_POLICY: list[Page] = [
    [
        ("h1", "Nexora Technologies - Travel and Expense Policy"),
        ("p", "Policy owner: Finance. Document reference: FIN-POL-011. Version 2.1. Effective date: 1 July 2025."),
        ("h2", "1. Scope"),
        ("p", "This policy covers business travel and business expenses incurred by employees on behalf of "
              "Nexora Technologies. Personal travel combined with business travel is permitted only when the "
              "additional cost is paid by the employee."),
        ("h2", "2. Travel Approval"),
        ("p", "All domestic business travel must be approved in advance by the reporting manager through "
              "TravelDesk. International travel additionally requires approval from a Vice President and must be "
              "requested at least 21 days before departure."),
    ],
    [
        ("h2", "3. Travel Class and Accommodation"),
        ("p", "Employees in grades E1 to E4 travel economy class for all flights. Employees in grade E5 and above "
              "may travel business class on flights longer than 6 hours. Rail travel is booked in AC 2-tier for all "
              "grades."),
        ("p", "Hotel limits per night: INR 6,000 in metro cities and INR 4,000 in other cities for grades E1 to "
              "E4; INR 9,000 in metro cities and INR 6,000 in other cities for grade E5 and above."),
        ("h2", "4. Daily Allowance (Per Diem)"),
        ("p", "From 1 July 2025 the domestic per diem is INR 1,500 per day for meals and incidental expenses "
              "(previously INR 1,200). The international per diem is USD 60 per day. Per diem is not paid for days "
              "on which meals are provided by a client or event organiser."),
        ("p", "Use of a personal car for business travel is compensated at INR 12 per kilometre."),
    ],
    [
        ("h2", "5. Expense Claims and Settlement"),
        ("p", "To get money back for business costs you paid yourself, submit an expense claim in ExpenseHub "
              "within 30 days of the expense date or the end of the trip. Attach itemised receipts for every "
              "expense above INR 500. Claims submitted after 60 days are rejected unless approved by the Finance "
              "Controller."),
        ("p", "Claims are approved by the reporting manager and audited by Finance. Approved claims are paid with "
              "the next payroll cycle, normally within 10 working days of approval."),
        ("h2", "6. Corporate Card"),
        ("p", "Employees who travel more than four times per quarter may apply for a Nexora corporate card. "
              "Personal expenses must never be charged to the corporate card."),
        ("h2", "7. Non-Payable Expenses"),
        ("p", "Nexora does not pay for alcohol, traffic fines, personal entertainment, upgrades beyond the "
              "permitted travel class, or expenses for accompanying family members."),
    ],
]

IT_SECURITY_POLICY: list[Page] = [
    [
        ("h1", "Nexora Technologies - IT Security Policy"),
        ("p", "Policy owner: Information Security Office. Document reference: IT-SEC-001. Version 4.2. "
              "Effective date: 15 January 2025."),
        ("h2", "1. Passwords and Authentication"),
        ("p", "Passwords must be at least 14 characters long and must not reuse any of the previous 10 passwords. "
              "Multi-factor authentication (MFA) is mandatory for email, VPN, NexPortal and all production systems. "
              "Passwords must never be shared, including with IT Support staff."),
        ("h2", "2. Devices"),
        ("p", "Only company-managed laptops may connect to the corporate network. All laptops use full-disk "
              "encryption. USB mass-storage devices are blocked by default; exceptions require approval from the "
              "Information Security Office."),
    ],
    [
        ("h2", "3. Reporting a Security Incident"),
        ("p", "Report any suspected security incident - such as a lost or stolen laptop, a phishing email you "
              "clicked, malware, or unauthorised access - within 1 hour of discovery. Report it by emailing "
              "security@nexora.example or calling the Security Operations Centre (SOC) hotline on extension 4455, "
              "available 24x7."),
        ("p", "For suspected phishing emails that you have not clicked, use the Report Phish button in Outlook. "
              "Do not forward suspicious emails to colleagues."),
        ("p", "After reporting, do not attempt to investigate or clean the device yourself. Disconnect it from the "
              "network if instructed by the SOC and keep it powered on for forensic analysis."),
        ("h2", "4. Data Classification"),
        ("p", "Company information is classified as Public, Internal, Confidential or Restricted. Confidential and "
              "Restricted data must not be uploaded to personal cloud storage or to external AI tools."),
    ],
    [
        ("h2", "5. Remote Access"),
        ("p", "Access to internal systems from outside the office requires the Nexora VPN. Public Wi-Fi may be "
              "used only while connected to the VPN."),
        ("h2", "6. Acceptable Use"),
        ("p", "Company systems are provided for business use. Limited personal use is allowed provided it does not "
              "interfere with work, breach the Code of Conduct, or introduce security risk. Installing unapproved "
              "software is prohibited."),
        ("h2", "7. Violations"),
        ("p", "Violations of this policy may result in disciplinary action under the Code of Conduct, up to and "
              "including termination of employment."),
    ],
]

BENEFITS: list[Page] = [
    [
        ("h1", "Nexora Technologies - Employee Benefits Guide"),
        ("p", "Owner: Human Resources (Total Rewards). Document reference: HR-BEN-002. Effective date: 1 April 2025."),
        ("h2", "1. Health Insurance"),
        ("p", "All full-time employees are covered from their joining date by a group health insurance family "
              "floater of INR 5,00,000 per year covering the employee, spouse and up to two children. Employees may "
              "add dependent parents by paying the additional premium through payroll."),
        ("p", "Group term life insurance cover is three times annual fixed salary. Group personal accident cover "
              "is INR 25,00,000."),
    ],
    [
        ("h2", "2. Leave Travel Allowance (LTA)"),
        ("p", "Leave Travel Allowance (LTA) is a benefit for domestic travel taken while on annual leave."),
        ("p", "LTA eligibility: confirmed employees in grade E2 and above. Employees on probation are not eligible "
              "for LTA. The annual LTA amount is equal to one month of basic salary."),
        ("p", "LTA can be claimed for two journeys in a block of four calendar years, in line with applicable tax "
              "rules. The journey must be combined with at least 3 consecutive days of approved annual leave. Only "
              "travel fares (air, rail or bus) for the employee and dependent family members qualify; hotel stays "
              "and meals do not qualify for LTA."),
        ("p", "LTA claims are submitted in ExpenseHub under the LTA category with tickets and boarding passes, "
              "no later than 15 February of the financial year in which the travel took place."),
    ],
    [
        ("h2", "3. Wellness and Learning"),
        ("p", "Employees receive a wellness allowance of INR 12,000 per year for gym memberships, sports or "
              "wellness programs. The Employee Assistance Programme (EAP) provides free, confidential counselling "
              "for employees and their families."),
        ("p", "Each employee has a learning budget of INR 40,000 per financial year for courses and "
              "certifications approved by the reporting manager."),
        ("h2", "4. Retirement Benefits"),
        ("p", "Nexora contributes to the Employees' Provident Fund as required by law. Employees may opt in to the "
              "National Pension System (NPS) through payroll."),
        ("h2", "5. Company Cars"),
        ("p", "Company cars are not provided. Employees in grade E6 and above may opt for a car lease scheme "
              "through payroll."),
    ],
]

WFH_POLICY: list[Page] = [
    [
        ("h1", "Nexora Technologies - Work From Home Policy"),
        ("p", "Policy owner: Human Resources. Document reference: HR-POL-009. Version 2.0. Effective date: "
              "1 February 2025. This version replaces the hybrid pilot guidelines issued in 2024."),
        ("h2", "1. Hybrid Working Model"),
        ("p", "Eligible employees may work from home for up to 2 days per week. The remaining days are worked from "
              "the assigned Nexora office. Teams agree their office days with the reporting manager and record them "
              "in NexPortal."),
        ("h2", "2. Eligibility"),
        ("p", "Work from home is available to employees who have completed probation. Roles that require physical "
              "presence - Facilities, Hardware Lab and Front Desk - are not eligible."),
    ],
    [
        ("h2", "3. Working Expectations"),
        ("p", "While working from home, employees must be reachable during core hours of 11:00 to 16:00 IST, "
              "connect through the Nexora VPN, and work from a private space where confidential information cannot "
              "be overheard or seen."),
        ("h2", "4. Internet Allowance"),
        ("p", "Employees approved for hybrid working receive an internet allowance of INR 1,000 per month, paid "
              "with salary."),
        ("h2", "5. Exceptions"),
        ("p", "Employees with a documented medical need may request full remote work for up to 3 months. Such "
              "requests require approval from both the HR Business Partner and the department head. Extensions "
              "beyond 3 months are reviewed case by case."),
        ("p", "Managers may suspend work from home for an individual or team during critical delivery periods with "
              "at least one week of notice."),
    ],
]

CODE_OF_CONDUCT: list[Page] = [
    [
        ("h1", "Nexora Technologies - Code of Conduct"),
        ("p", "Owner: Legal & Compliance. Document reference: LC-COC-001. Effective date: 1 January 2025."),
        ("h2", "1. Respect in the Workplace"),
        ("p", "Nexora has zero tolerance for harassment, discrimination or bullying. Complaints of sexual "
              "harassment are handled by the Internal Committee under the Prevention of Sexual Harassment (POSH) "
              "framework and can be reported to ic@nexora.example."),
        ("h2", "2. Conflicts of Interest"),
        ("p", "Employees must disclose any outside employment, directorship or financial interest in a supplier, "
              "customer or competitor to Legal & Compliance before accepting it."),
    ],
    [
        ("h2", "3. Gifts and Hospitality"),
        ("p", "Employees may accept gifts with a value of up to INR 2,000 per gift from a business partner. Gifts "
              "above this value must be declared within 7 days and returned or handed to Legal & Compliance. Cash "
              "or cash equivalents must never be accepted."),
        ("h2", "4. Anti-Bribery"),
        ("p", "Offering or accepting bribes, facilitation payments or kickbacks is prohibited in all circumstances."),
        ("h2", "5. Speaking Up"),
        ("p", "Concerns about unethical behaviour can be raised confidentially through the Ethics Hotline at "
              "ethics@nexora.example. Nexora prohibits retaliation against anyone who raises a concern in good "
              "faith."),
        ("h2", "6. Social Media"),
        ("p", "Employees must not share confidential company information on social media or speak on behalf of "
              "Nexora without approval from Corporate Communications."),
    ],
]

FAQ_MARKDOWN = f"""# Nexora Technologies - Company FAQ

> {DISCLAIMER}

Last updated: 10 October 2024. Maintained by the Employee Experience team.

## How many days can I work from home?

Under the hybrid arrangement, employees can work from home up to 3 days per week after completing probation.

## When is salary credited?

Salaries are credited on the last working day of each month. Payslips are in NexPortal under My Pay.

## What is the daily allowance for domestic business travel?

The domestic per diem is INR 1,200 per day for meals and incidental expenses.

## Who do I contact for IT problems?

Raise a ticket on the IT Service Desk portal or call extension 2020 between 08:00 and 20:00 IST. For security incidents, use the SOC hotline on extension 4455 instead.

## How do I get a new laptop or accessories?

Hardware requests are raised through the IT Service Desk portal and require reporting manager approval. Standard laptops are replaced every 4 years.

## Where can I find the holiday calendar?

The holiday calendar for each office is published on NexPortal in December for the following year.

## Is there a referral bonus?

Yes. Employees receive a referral bonus of INR 50,000 for each referred candidate who joins and completes 90 days of service. Referrals are submitted through NexPortal Careers.

## Where are the offices?

Nexora has offices in Bengaluru (headquarters), Pune and Hyderabad.
"""

ONBOARDING_SECTIONS: list[tuple[str, list[str]]] = [
    ("Welcome to Nexora", [
        "This guide explains what to expect during your first weeks at Nexora Technologies. Owner: Human "
        "Resources (Talent Onboarding). Document reference: HR-ONB-003. Effective date: 1 March 2025.",
    ]),
    ("Before Day One", [
        "Submit the following documents through the onboarding portal at least 3 working days before your joining "
        "date: signed offer letter, government photo ID, PAN card, address proof, educational certificates, and "
        "relieving letter from your previous employer.",
    ]),
    ("Your First Week", [
        "Day 1: Induction session with HR at 09:30, collection of your laptop and ID card, and NexPortal account "
        "activation.",
        "Day 2: IT setup - configure multi-factor authentication, VPN and email.",
        "Days 3 to 5: Team introductions and meetings with your onboarding buddy.",
    ]),
    ("Onboarding Buddy", [
        "Every new employee is assigned an onboarding buddy from their team for the first 60 days. The buddy helps "
        "with tools, processes and introductions but is not a reporting manager.",
    ]),
    ("Mandatory Training", [
        "Complete the following mandatory training modules within 30 days of joining: Information Security "
        "Awareness, Prevention of Sexual Harassment (POSH), and Code of Conduct. Completion is tracked in the "
        "Learning Hub and is a condition of probation confirmation.",
    ]),
    ("Probation", [
        "The probation period is 6 months. Your manager will set objectives during your first two weeks and "
        "complete a confirmation review in the final month of probation.",
    ]),
    ("Useful Contacts", [
        "HR Helpdesk: hr-helpdesk@nexora.example. IT Service Desk: extension 2020. Security Operations Centre: "
        "extension 4455.",
    ]),
]

PDF_DOCUMENTS: dict[str, tuple[str, list[Page]]] = {
    "HR/HR_Handbook.pdf": ("HR Handbook 2024", HR_HANDBOOK),
    "HR/Leave_Policy.pdf": ("Leave Policy", LEAVE_POLICY),
    "Finance/Travel_and_Expense_Policy.pdf": ("Travel and Expense Policy", TRAVEL_POLICY),
    "IT/IT_Security_Policy.pdf": ("IT Security Policy", IT_SECURITY_POLICY),
    "HR/Employee_Benefits.pdf": ("Employee Benefits", BENEFITS),
    "HR/Work_From_Home_Policy.pdf": ("Work From Home Policy", WFH_POLICY),
    "Compliance/Code_of_Conduct.pdf": ("Code of Conduct", CODE_OF_CONDUCT),
}


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "h1": base["Title"],
        "h2": base["Heading2"],
        "p": base["BodyText"],
        "disclaimer": ParagraphStyle("disclaimer", parent=base["BodyText"], fontSize=8, textColor="#7a1f1f"),
    }


def build_pdf(path: Path, title: str, pages: list[Page]) -> None:
    styles = _styles()
    story = []
    for index, page in enumerate(pages):
        story.append(Paragraph(DISCLAIMER, styles["disclaimer"]))
        story.append(Spacer(1, 0.3 * cm))
        for kind, text in page:
            story.append(Paragraph(text, styles[kind]))
            story.append(Spacer(1, 0.2 * cm))
        if index < len(pages) - 1:
            story.append(PageBreak())
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Nexora Technologies (fictional)")
    doc.build(story)


def build_onboarding_docx(path: Path) -> None:
    document = DocxDocument()
    document.add_heading("Nexora Technologies - Employee Onboarding Guide", level=0)
    document.add_paragraph(DISCLAIMER)
    for heading, paragraphs in ONBOARDING_SECTIONS:
        document.add_heading(heading, level=1)
        for text in paragraphs:
            document.add_paragraph(text)
    document.save(str(path))


def generate(target_dir: Path, overwrite: bool = False) -> list[Path]:
    created: list[Path] = []
    outputs: dict[str, object] = {**PDF_DOCUMENTS, "HR/Employee_Onboarding_Guide.docx": None, "General/Company_FAQ.md": None}
    for relative in outputs:
        path = target_dir / relative
        if path.exists() and not overwrite:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative in PDF_DOCUMENTS:
            title, pages = PDF_DOCUMENTS[relative]
            build_pdf(path, title, pages)
        elif relative.endswith(".docx"):
            build_onboarding_docx(path)
        else:
            path.write_text(FAQ_MARKDOWN, encoding="utf-8")
        created.append(path)
    return created


def main() -> None:
    from backend.app.core.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=None, help="Output directory (defaults to DOCUMENTS_DIR)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate files that already exist")
    args = parser.parse_args()

    target = args.target or get_settings().documents_dir
    created = generate(target, overwrite=args.overwrite)
    print(f"Generated {len(created)} document(s) in {target}")
    for path in created:
        print(f"  - {path.relative_to(target)}")


if __name__ == "__main__":
    main()
