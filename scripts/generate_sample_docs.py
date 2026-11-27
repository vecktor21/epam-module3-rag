"""Generate small annotated sample dataset (theme: 'Remote Work Handbook' of a fictional company)."""
from pathlib import Path

from docx import Document
from pptx import Presentation

OUT = Path(__file__).resolve().parent.parent / "sample_docs"
OUT.mkdir(exist_ok=True)


def make_docx(name, title, sections):
    d = Document()
    d.add_heading(title, 0)
    for heading, text in sections:
        d.add_heading(heading, 1)
        d.add_paragraph(text)
    d.save(OUT / name)


def make_pptx(name, title, slides):
    p = Presentation()
    s = p.slides.add_slide(p.slide_layouts[0])
    s.shapes.title.text = title
    s.placeholders[1].text = "Acme Corp internal training"
    for heading, bullets in slides:
        s = p.slides.add_slide(p.slide_layouts[1])
        s.shapes.title.text = heading
        tf = s.placeholders[1].text_frame
        tf.text = bullets[0]
        for b in bullets[1:]:
            tf.add_paragraph().text = b
    p.save(OUT / name)


make_docx("remote_work_policy.docx", "Acme Corp Remote Work Policy", [
    ("Eligibility", "All full-time employees who have completed their 3-month probation may work remotely up to 3 days per week."),
    ("Equipment", "Acme provides a laptop and a monitor. Employees receive a one-time home-office stipend of 500 EUR."),
    ("Core hours", "Everyone must be available between 11:00 and 16:00 CET for meetings, regardless of location."),
    ("Security", "Company data must only be accessed via the corporate VPN. Public Wi-Fi without VPN is forbidden."),
])
make_docx("onboarding_guide.docx", "Acme Corp New Hire Onboarding Guide", [
    ("First week", "On day one new hires receive accounts, meet their buddy, and attend the security briefing."),
    ("Mentoring", "Every new hire is assigned a mentor for 3 months with weekly 1:1 meetings."),
    ("Learning budget", "Each employee has an annual learning budget of 1000 EUR for courses and conferences."),
])
make_pptx("remote_work_training.pptx", "Remote Work Best Practices", [
    ("Communication", ["Use Slack for quick questions", "Use email for formal decisions", "Daily standup at 11:15 CET"]),
    ("Staying healthy", ["Take a 5-minute break every hour", "Set a fixed end of workday", "Use the 500 EUR stipend for an ergonomic chair"]),
    ("Security checklist", ["Always connect to the VPN", "Lock your screen when away", "Report lost devices within 24 hours"]),
])
print("Generated files in", OUT)
