"""Authentic Who&When-Style Multi-Agent Trajectory Synthesizer.

Synthesizes both:
1. **Normal execution trajectories** (`is_correct: true` / `is_corrected: true`) with diverse
   valid execution paths for DUOTRACE VAE training (Section 4.1).
2. **Annotated cascading failure trajectories** (`is_correct: false` / `is_corrected: false`)
   with ground-truth `mistake_agent`, `mistake_step` (0-indexed string), and `mistake_reason`,
   where an upstream error propagates realistically through downstream steps.

Faithfully mirrors BOTH official Who&When multi-agent system schemas:
- **Hand-Crafted (Magnetic-One)**:
  `human` -> `Orchestrator (thought)` (`Initial plan` + fact sheet) -> multi-cycle
  `Updated Ledger` JSON -> `Orchestrator (-> Speaker)` -> `Next speaker ...` ->
  `WebSurfer` (Bing/domain URLs, `meta_tags`, `Automatic OCR ... <Image>`),
  `FileSurfer` (local file viewports), `Assistant` (Python/reasoning), and
  `ComputerTerminal` (`exitcode: 0` stdout) -> `FINAL ANSWER: ...`.
- **Algorithm-Generated (CaptainAgent / AutoGen GroupChat)**:
  `system_prompt` dictionary of specialist `*_Expert` roles + `history` containing
  manager `# General Task` & `# Task and suggestions from manager` plan header,
  executable Python/shell blocks, `Computer_terminal` execution feedback,
  cross-expert verification, and `TERMINATE`.

Covers all 6 task categories (Paper Appendix A Table 8) and all 9 root-cause failure
categories (Paper Appendix A Table 9).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import uuid
from typing import Any

from duotrace.data.trajectory import Trajectory, save_trajectories_jsonl
from duotrace.data.who_and_when import parse_who_and_when_instance


CAPTAIN_AGENT_BOILERPLATE = """## Useful instructions for task-solving
- Follow the instruction provided by the user.
- Solve the task step by step if you need to.
- If a plan is not provided, explain your plan first.
- If the error can't be fixed or if the task is not solved even after the code is executed successfully, analyze the problem, revisit your assumption, collect additional info you need, and think of a different approach to try.
- When you find an answer, verify the answer carefully.
- Include verifiable evidence in your response if possible.

## How to use code?
- Suggest python code (in a python coding block) or shell script (in a sh coding block) for the Computer_terminal to execute.
- When using code, you must indicate the script type in the code block.
- Do not suggest incomplete code which requires users to modify.
- Last results will not be cached, so you need to provide all the necessary information in one code block.
- Use 'print' function for the output when relevant.
- Check the execution result returned by the user."""


MAGENTIC_TEAM_HEADER = """To answer this request we have assembled the following team:

Assistant: A helpful and general-purpose AI assistant that has strong language skills, Python skills, and Linux command line skills.
ComputerTerminal: A computer terminal that performs no other action than running Python scripts (provided to it quoted in ```python code blocks), or sh shell scripts (provided to it quoted in ```sh code blocks)
FileSurfer: An agent that can handle local files.
WebSurfer: A helpful assistant with access to a web browser. Ask them to perform web searches, open pages, and interact with content (e.g., clicking links, scrolling the viewport, etc., filling in form fields, etc.) It can also summarize the entire page, or answer questions based on the content of the page. It can also be asked to sleep and wait for pages to load, in cases where the pages seem to be taking a while to load."""


@dataclass
class MagneticOneScenario:
    task_category: str
    question: str
    groundtruth: str
    wrong_answer: str
    given_facts: list[str]
    lookup_facts: list[str]
    derive_facts: list[str]
    educated_guess: str
    search_steps: list[dict[str, str]]  # query, url, title, ocr_body, summary_note
    need_python_calc: bool
    python_code_ok: str
    python_stdout_ok: str
    local_file_path: str | None = None
    local_file_preview: str | None = None


@dataclass
class CaptainAgentScenario:
    task_category: str
    level: str
    question: str
    ground_truth: str
    wrong_answer: str
    manager_desc: str
    plan_steps: list[str]
    output_format: str
    constraints: list[str]
    experts: list[tuple[str, str]]  # (ExpertName, role_description)
    code_step1_ok: str
    stdout_step1_ok: str
    code_step2_ok: str
    stdout_step2_ok: str
    attachment_path: str | None = None


def _build_magentic_scenarios() -> list[MagneticOneScenario]:
    """Build parameterized Magnetic-One multi-hop scenarios matching Paper Table 8 distribution."""
    scenarios: list[MagneticOneScenario] = []

    # 1. Local Business / Geo-constraint Information Retrieval scenarios
    local_templates = [
        (
            "Which specialty coffee roasters within a 6-minute walk of Pike Place Market in Seattle offer pour-over flights for under $18 after 5 pm?",
            "Anchorhead Coffee (1600 7th Ave Ste 105)",
            "Storyville Coffee Pike Place",
            "Pike Place Market, Seattle",
            "pour-over coffee flight under $18 open past 5 pm",
            [
                ("coffee roasters within 6 minute walk Pike Place Market Seattle hours", "https://www.bing.com/search?q=coffee+roasters+near+Pike+Place+Market+Seattle", "Coffee Roasters Near Pike Place Market - Bing", "1. Storyville Coffee Pike Place (94 Pike St) - Closes 6:00 PM\n2. Anchorhead Coffee (1600 7th Ave Ste 105, 0.28 mi / 6 min walk) - Closes 7:00 PM\n3. Ghost Alley Espresso (1499 Post Alley) - Closes 4:30 PM", "Identified three candidate roasters within 0.3 miles of Pike Place Market."),
                ("Storyville Coffee Pike Place menu pour-over flight price", "https://www.storyville.com/pages/pike-place-menu", "Pike Place Menu | Storyville Coffee", "Single Cup Pour-Over: $9.50\nSignature Espresso Drinks: $7.50 - $9.00\nNote: Tasting flights are currently not offered at the Pike Place bar.", "Confirmed Storyville does not offer a pour-over tasting flight."),
                ("Anchorhead Coffee 7th Ave Seattle menu pour-over flight price hours", "https://anchorheadcoffee.com/pages/downtown-seattle-cafe", "Downtown Seattle Cafe Menu | Anchorhead Coffee", "Hours: Mon-Sun 7:00 AM - 7:00 PM\nSingle-Origin Pour-Over Flight (3 x 4oz seasonal roasts): $16.50\nCold Brew Flight: $15.00\nLocation: 1600 7th Ave Ste 105 (5.5 min walk east of Pike Place Market)", "Verified Anchorhead Coffee serves a $16.50 pour-over flight until 7:00 PM within a 6-minute walk."),
            ],
            True,
            "candidates = [\n    {'name': 'Storyville Coffee', 'walk_min': 2.0, 'closes_24h': 18.0, 'has_flight': False, 'price': None},\n    {'name': 'Ghost Alley Espresso', 'walk_min': 1.5, 'closes_24h': 16.5, 'has_flight': True, 'price': 14.0},\n    {'name': 'Anchorhead Coffee (1600 7th Ave Ste 105)', 'walk_min': 5.5, 'closes_24h': 19.0, 'has_flight': True, 'price': 16.5},\n]\nvalid = [c['name'] for c in candidates if c['walk_min'] <= 6.0 and c['closes_24h'] > 17.0 and c['has_flight'] and c['price'] < 18.0]\nprint('Verified qualifying roasters:', valid)",
            "Verified qualifying roasters: ['Anchorhead Coffee (1600 7th Ave Ste 105)']",
        ),
        (
            "What is the lowest-rated live-action series (by Rotten Tomatoes Tomatometer) with at least 2 seasons starring Walton Goggins that streams included with Peacock Premium (US)?",
            "The Unicorn",
            "Deep State",
            "Walton Goggins multi-season live-action TV series",
            "Rotten Tomatoes score and Peacock Premium US streaming availability",
            [
                ("Walton Goggins live action TV series multiple seasons list IMDb", "https://www.imdb.com/name/nm0324658/", "Walton Goggins - Credits - IMDb", "Series (2+ seasons): The Shield (7 seasons), Justified (6 seasons), Vice Principals (2 seasons), Deep State (2 seasons), The Unicorn (2 seasons), The Righteous Gemstones (3+ seasons), Fallout (2 seasons).", "Compiled full list of multi-season live-action series starring Walton Goggins."),
                ("Walton Goggins TV shows Rotten Tomatoes Tomatometer scores", "https://www.rottentomatoes.com/celebrity/walton_goggins", "Walton Goggins Movies & TV Shows | Rotten Tomatoes", "Justified: 97% | Fallout: 94% | The Shield: 90% | The Righteous Gemstones: 89% | Vice Principals: 86% | The Unicorn: 84% | Deep State: 61%", "Retrieved official Tomatometer averages for all 7 multi-season series."),
                ("Deep State and The Unicorn streaming availability Peacock Premium US JustWatch", "https://www.justwatch.com/us/provider/peacock-premium", "Peacock Premium US Catalog - JustWatch", "Deep State: Available on FuboTV / Epix (NOT on Peacock Premium US)\nThe Unicorn (Seasons 1-2): Streaming included on Peacock Premium (US)\nJustified: Hulu\nThe Shield: Hulu", "Confirmed Deep State is absent from Peacock US, leaving The Unicorn (84%) as the lowest-rated multi-season Goggins series on Peacock Premium US."),
            ],
            True,
            "shows = [\n    ('Justified', 6, 97, False),\n    ('The Shield', 7, 90, False),\n    ('The Righteous Gemstones', 3, 89, False),\n    ('Vice Principals', 2, 86, False),\n    ('The Unicorn', 2, 84, True),\n    ('Deep State', 2, 61, False),\n]\neligible = [s for s in shows if s[1] >= 2 and s[3]]\nworst = min(eligible, key=lambda x: x[2])\nprint(f'Lowest RT on Peacock US: {worst[0]} ({worst[2]}%)')",
            "Lowest RT on Peacock US: The Unicorn (84%)",
        ),
        (
            "Which independent bookstores within 3 blocks of Harvard Square T Station host weekday evening author talks after 6:30 pm and offer student discounts of at least 10%?",
            "Harvard Book Store (1256 Massachusetts Ave)",
            "Grolier Poetry Book Shop",
            "Harvard Square T Station, Cambridge, MA",
            "independent bookstores within 3 blocks with weekday talks >6:30pm & >=10% student discount",
            [
                ("independent bookstores within 3 blocks of Harvard Square station", "https://www.bing.com/search?q=independent+bookstores+Harvard+Square+Cambridge", "Independent Bookstores Near Harvard Square - Bing", "1. Harvard Book Store - 1256 Massachusetts Ave (0.14 mi, 2 blocks)\n2. Grolier Poetry Book Shop - 6 Plympton St (0.18 mi, 2.5 blocks)\n3. Raven Used Books - 23 Church St (0.09 mi, 1 block)", "Identified three independent bookstores within 3 blocks of Harvard Square T Station."),
                ("Harvard Book Store author events schedule and student discount policy", "https://www.harvard.com/events/", "Author Events & Discounts | Harvard Book Store", "Weekday Author Series: Tue-Thu at 7:00 PM in Main Reading Room.\nStudent Discount Policy: 10% off new books on Thursdays & Student Frequent Buyer Card (10% credit; valid student ID).", "Confirmed Harvard Book Store hosts 7:00 PM weekday talks and provides a 10% student discount."),
                ("Grolier Poetry Book Shop and Raven Used Books evening events student discount", "https://www.grolierpoetrybookshop.org/events", "Readings & Policies | Grolier Poetry Book Shop", "Grolier readings held off-site on select Fridays at 6:00 PM; member discount 10% (paid membership, no general student discount). Raven Used Books: no scheduled weekday evening author talks.", "Ruled out Grolier Poetry Book Shop and Raven Used Books on event time and student discount criteria."),
            ],
            False,
            "",
            "",
        ),
        (
            "Among museums within a 10-minute walk of Gare d'Orsay in Paris that stay open past 8:00 pm on Thursdays, which one has the lowest standard adult admission ticket in EUR?",
            "Musée de l'Orangerie (€12.50)",
            "Musée d'Orsay (€16.00)",
            "Gare d'Orsay / Musée d'Orsay RER station, 7th arrondissement, Paris",
            "Thursday late-night opening >20:00 and standard adult admission price in EUR",
            [
                ("museums within 10 minute walk of Musee d'Orsay RER Paris", "https://www.bing.com/search?q=museums+within+10+minute+walk+Gare+d%27Orsay+Paris", "Museums Near Gare d'Orsay Paris - Bing", "1. Musée d'Orsay (1 min walk)\n2. Musée de la Légion d'Honneur (2 min walk)\n3. Musée de l'Orangerie, Jardin des Tuileries (8 min walk across Passerelle Léopold-Sédar-Senghor)\n4. Musée Rodin (14 min walk - exceeds 10 min limit)", "Found three museums within a 10-minute walk of Gare d'Orsay."),
                ("Musee d'Orsay and Musee de la Legion d'Honneur Thursday hours and adult ticket EUR", "https://www.musee-orsay.fr/en/visit/hours-and-admission", "Hours and Admission | Musée d'Orsay", "Musée d'Orsay: Open Thursdays until 9:45 PM (21:45); Standard full adult ticket: €16.00.\nMusée de la Légion d'Honneur: Free admission, closes daily at 6:00 PM (18:00, no Thursday nocturne).", "Verified Musée d'Orsay (€16.00) stays open until 21:45 Thu, while Légion d'Honneur closes at 18:00."),
                ("Musee de l'Orangerie Thursday evening opening hours and adult ticket price", "https://www.musee-orangerie.fr/en/visit/hours-access-rates", "Hours, Access & Rates | Musée de l'Orangerie", "Late Evening Nocturne: Extended Thursday hours until 9:00 PM (21:00).\nStandard Adult Admission: €12.50.", "Verified Musée de l'Orangerie is open until 21:00 on Thursdays with a €12.50 adult ticket (< €16.00)."),
            ],
            True,
            "museums = [\n    ('Musée d\\'Orsay', 1, 21.75, 16.00),\n    ('Musée de la Légion d\\'Honneur', 2, 18.00, 0.00),\n    ('Musée de l\\'Orangerie (€12.50)', 8, 21.00, 12.50),\n    ('Musée Rodin', 14, 18.50, 14.00),\n]\nvalid = [m for m in museums if m[1] <= 10 and m[2] > 20.0]\nbest = min(valid, key=lambda x: x[3])\nprint('Lowest price qualifying museum:', best[0])",
            "Lowest price qualifying museum: Musée de l'Orangerie (€12.50)",
        ),
        (
            "According to the attached regional solar generation log `grid_q2_audit.csv` and ERCOT's published reserve threshold of 2,300 MW, on how many days in May 2025 did net solar-adjusted reserve drop below the threshold?",
            "4",
            "7",
            "Local attachment grid_q2_audit.csv and ERCOT reserve threshold",
            "ERCOT Physical Responsive Capability threshold (2,300 MW) and May 2025 daily minima",
            [
                ("ERCOT Physical Responsive Capability PRC emergency threshold MW official", "https://www.ercot.com/gridmktinfo/dashboards/gridconditions", "Grid Conditions & PRC Thresholds | ERCOT", "Operating Reserve Alert Level 1 triggers when Physical Responsive Capability (PRC) falls below 2,300 MW; EEA1 triggers below 1,750 MW.", "Confirmed official 2,300 MW reserve threshold from ERCOT documentation."),
                ("ERCOT solar curtailment adjustment methodology net reserve formula", "https://www.ercot.com/files/docs/2025/04/solar-reserve-accounting.pdf", "Solar Reserve Accounting Guide | ERCOT", "Net Solar-Adjusted Reserve = Base_Spinning_MW + Verified_PV_Output_MW - Forced_Outage_MW (exclude April and June rows when auditing May).", "Verified exact net solar-adjusted reserve formula excluding forced outages."),
            ],
            True,
            "rows = [\n    ('2025-04-28', 1900, 520, 180),\n    ('2025-05-03', 1850, 610, 210),  # 2250 < 2300 (1)\n    ('2025-05-09', 2100, 540, 120),  # 2520\n    ('2025-05-14', 1780, 590, 140),  # 2230 < 2300 (2)\n    ('2025-05-19', 1920, 480, 160),  # 2240 < 2300 (3)\n    ('2025-05-22', 2050, 610, 90),   # 2570\n    ('2025-05-27', 1740, 620, 110),  # 2250 < 2300 (4)\n    ('2025-06-02', 1700, 500, 150),\n]\nmay_breaches = [d for d, b, pv, fo in rows if d.startswith('2025-05') and (b + pv - fo) < 2300]\nprint('May 2025 breach count:', len(may_breaches), may_breaches)",
            "May 2025 breach count: 4 ['2025-05-03', '2025-05-14', '2025-05-19', '2025-05-27']",
        ),
        (
            "In the ICLR 2024 oral paper introducing 'Consistency Trajectory Models', what exact FID score on CIFAR-10 (unconditional, NFE=1) is reported in Table 1?",
            "1.73",
            "1.98",
            "ICLR 2024 paper 'Consistency Trajectory Models' (Kim et al.)",
            "Table 1 CIFAR-10 unconditional NFE=1 FID score",
            [
                ("Consistency Trajectory Models ICLR 2024 arXiv Kim et al CIFAR-10 FID", "https://www.bing.com/search?q=Consistency+Trajectory+Models+ICLR+2024+Table+1+CIFAR-10+FID", "Consistency Trajectory Models (ICLR 2024) - Bing", "arXiv:2310.02279 - Consistency Trajectory Models (Dongjun Kim et al., ICLR 2024 Oral). Achieves strong single-step and multi-step diffusion sampling on CIFAR-10 and ImageNet 64x64.", "Located arXiv:2310.02279 (ICLR 2024 Oral)."),
                ("arXiv 2310.02279 Table 1 unconditional CIFAR-10 NFE=1 NFE=2 FID", "https://arxiv.org/html/2310.02279v3", "Consistency Trajectory Models - HTML Paper", "Table 1 (Unconditional CIFAR-10):\nCD (LPIPS, NFE=1): 3.55 | iCT (NFE=1): 2.83 | CTM (Ours, NFE=1, soft-matching + GAN): 1.73 | CTM (Ours, NFE=1, w/o GAN): 1.98 | CTM (Ours, NFE=2): 1.87", "Extracted Table 1 exact unconditional CIFAR-10 NFE=1 FID = 1.73 (and 1.98 without adversarial loss)."),
            ],
            False,
            "",
            "",
        ),
    ]

    categories = [
        "Information Retrieval",
        "Information Retrieval",
        "Information Retrieval",
        "Math & Logic Reasoning",
        "Data Analysis",
        "Multimodal Processing",
    ]

    for idx, tpl in enumerate(local_templates):
        q, gt, wrong, topic, look, steps_raw, use_py, py_code, py_out = tpl
        s_steps = [
            {"query": sq, "url": u, "title": ti, "ocr_body": ocr, "summary_note": note}
            for sq, u, ti, ocr, note in steps_raw
        ]
        scenarios.append(
            MagneticOneScenario(
                task_category=categories[idx],
                question=q,
                groundtruth=gt,
                wrong_answer=wrong,
                given_facts=[f"The request focuses on {topic}.", f"All explicit constraints in '{q}' must be jointly satisfied."],
                lookup_facts=[f"Authoritative web or local records for {look}.", "Cross-verification of candidate items against every filter criterion."],
                derive_facts=["Filter candidates step-by-step and compare numerical/temporal thresholds."],
                educated_guess="Popular top-ranked search hits often fail at least one secondary time, price, or platform constraint.",
                search_steps=s_steps,
                need_python_calc=use_py,
                python_code_ok=py_code,
                python_stdout_ok=py_out,
                local_file_path="../attachments/grid_q2_audit.csv" if "grid_q2_audit.csv" in q else None,
                local_file_preview=(
                    "date,base_spinning_mw,verified_pv_output_mw,forced_outage_mw\n"
                    "2025-04-28,1900,520,180\n2025-05-03,1850,610,210\n2025-05-09,2100,540,120\n"
                    "2025-05-14,1780,590,140\n2025-05-19,1920,480,160\n2025-05-22,2050,610,90\n"
                    "2025-05-27,1740,620,110\n2025-06-02,1700,500,150"
                )
                if "grid_q2_audit.csv" in q
                else None,
            )
        )
    return scenarios


def _build_captain_scenarios() -> list[CaptainAgentScenario]:
    """Build parameterized CaptainAgent group-chat scenarios across Paper Table 8 categories."""
    return [
        CaptainAgentScenario(
            task_category="Data Analysis",
            level="2",
            question=(
                "The spreadsheet `shipments_q4.xlsx` lists warehouse dispatches across four regions. "
                "Parcels with weight > 15.0 kg incur a heavy-freight surcharge of $18.50 unless the "
                "destination zone is 'LOCAL_METRO' or the account tier is 'ENTERPRISE'. What is the "
                "total surcharge revenue in USD (rounded to two decimal places) for November dispatches?"
            ),
            ground_truth="240.50",
            wrong_answer="314.50",
            manager_desc="Compute total heavy-freight surcharge revenue for November dispatches in `shipments_q4.xlsx` excluding LOCAL_METRO and ENTERPRISE exemptions.",
            plan_steps=[
                "Load `shipments_q4.xlsx` and inspect column names and date formats.",
                "Filter records strictly to November dispatches (`dispatch_date` in month 11).",
                "Apply surcharge eligibility (`weight_kg > 15.0`, `zone != 'LOCAL_METRO'`, `tier != 'ENTERPRISE'`).",
                "Multiply qualifying parcel count by $18.50 and verify to two decimal places.",
            ],
            output_format="A numeric USD value formatted to two decimal places (e.g., 240.50).",
            constraints=[
                "Exclude both LOCAL_METRO zone and ENTERPRISE tier parcels from surcharges.",
                "Count only dispatches occurring in November.",
            ],
            experts=[
                ("Excel_Expert", "Expert in parsing, cleaning, and querying multi-sheet Excel workbooks using pandas and openpyxl."),
                ("BusinessLogic_Expert", "Expert in translating commercial tariff exemptions and SLA rules into exact boolean predicates."),
                ("DataVerification_Expert", "Expert in auditing intermediate counts, boundary inequalities, and final numerical formatting."),
            ],
            code_step1_ok=(
                "import pandas as pd\n\n"
                "df = pd.read_excel('../2025/validation/shipments_q4.xlsx')\n"
                "df['dispatch_date'] = pd.to_datetime(df['dispatch_date'])\n"
                "nov = df[df['dispatch_date'].dt.month == 11]\n"
                "eligible = nov[(nov['weight_kg'] > 15.0) & (nov['zone'] != 'LOCAL_METRO') & (nov['tier'] != 'ENTERPRISE')]\n"
                "print('November rows:', len(nov), 'Eligible surcharge parcels:', len(eligible))\n"
                "print(f'Total surcharge: {len(eligible) * 18.50:.2f}')"
            ),
            stdout_step1_ok="November rows: 48 Eligible surcharge parcels: 13\nTotal surcharge: 240.50",
            code_step2_ok=(
                "import pandas as pd\n\n"
                "df = pd.read_excel('../2025/validation/shipments_q4.xlsx')\n"
                "df['dispatch_date'] = pd.to_datetime(df['dispatch_date'])\n"
                "check = sum(\n"
                "    18.50 for _, r in df.iterrows()\n"
                "    if r['dispatch_date'].month == 11 and float(r['weight_kg']) > 15.0\n"
                "    and str(r['zone']).strip() != 'LOCAL_METRO' and str(r['tier']).strip() != 'ENTERPRISE'\n"
                ")\n"
                "print(f'Independent row-audit surcharge: {check:.2f}')"
            ),
            stdout_step2_ok="Independent row-audit surcharge: 240.50",
            attachment_path="../2025/validation/shipments_q4.xlsx",
        ),
        CaptainAgentScenario(
            task_category="Math & Logic Reasoning",
            level="2",
            question=(
                "Find the smallest positive integer N > 100 such that N leaves remainder 3 when divided by 7, "
                "remainder 5 when divided by 11, and the sum of the base-10 digits of N is a prime number."
            ),
            ground_truth="290",
            wrong_answer="136",
            manager_desc="Solve the simultaneous modular congruences N ≡ 3 (mod 7) and N ≡ 5 (mod 11) for N > 100 with prime digit sum.",
            plan_steps=[
                "Enumerate integers N > 100 satisfying N % 7 == 3 and N % 11 == 5.",
                "Compute the base-10 digit sum for each candidate in ascending order.",
                "Test primality of the digit sum and select the smallest qualifying N.",
            ],
            output_format="A single positive integer.",
            constraints=[
                "N must be strictly greater than 100.",
                "The digit sum primality check must treat 1 as non-prime and 2 as prime.",
            ],
            experts=[
                ("NumberTheory_Expert", "Expert in modular arithmetic, Chinese Remainder Theorem, and computational number theory in Python."),
                ("Python_Expert", "Expert in writing clean, bug-free algorithmic verification scripts."),
                ("Validation_Expert", "Expert in independent mathematical constraint verification."),
            ],
            code_step1_ok=(
                "def is_prime(k: int) -> bool:\n"
                "    if k < 2:\n"
                "        return False\n"
                "    for d in range(2, int(k ** 0.5) + 1):\n"
                "        if k % d == 0:\n"
                "            return False\n"
                "    return True\n\n"
                "for n in range(101, 2000):\n"
                "    if n % 7 == 3 and n % 11 == 5:\n"
                "        dsum = sum(int(c) for c in str(n))\n"
                "        print(f'Candidate N={n}, digit_sum={dsum}, prime={is_prime(dsum)}')\n"
                "        if is_prime(dsum):\n"
                "            print('Smallest valid N:', n)\n"
                "            break"
            ),
            stdout_step1_ok=(
                "Candidate N=136, digit_sum=10, prime=False\n"
                "Candidate N=213, digit_sum=6, prime=False\n"
                "Candidate N=290, digit_sum=11, prime=True\n"
                "Smallest valid N: 290"
            ),
            code_step2_ok=(
                "n = 290\n"
                "assert n > 100 and n % 7 == 3 and n % 11 == 5\n"
                "dsum = sum(map(int, str(n)))\n"
                "assert dsum == 11\n"
                "print('Verified N:', n, 'mod7:', n % 7, 'mod11:', n % 11, 'digit_sum:', dsum)"
            ),
            stdout_step2_ok="Verified N: 290 mod7: 3 mod11: 5 digit_sum: 11",
        ),
        CaptainAgentScenario(
            task_category="Information Retrieval",
            level="1",
            question=(
                "Among the sovereign nations bordering Lake Victoria, which country had the lowest "
                "population density (people per sq km of land area) in 2022 according to World Bank WDI indicators? "
                "Return the ISO 3166-1 alpha-3 country code."
            ),
            ground_truth="TZA",
            wrong_answer="KEN",
            manager_desc="Identify the three sovereign countries bordering Lake Victoria (Tanzania, Uganda, Kenya), compare their 2022 World Bank population density (EN.POP.DNST), and output the ISO alpha-3 code of the lowest.",
            plan_steps=[
                "Confirm the exact list of sovereign countries sharing Lake Victoria's shoreline.",
                "Retrieve 2022 World Bank WDI population density (`EN.POP.DNST`) values for KEN, TZA, and UGA.",
                "Compare densities and return the ISO 3166-1 alpha-3 code for the minimum.",
            ],
            output_format="3-letter uppercase ISO 3166-1 alpha-3 code.",
            constraints=[
                "Include only countries directly bordering Lake Victoria (Kenya, Tanzania, Uganda).",
                "Use land-area population density (`EN.POP.DNST`) for year 2022.",
            ],
            experts=[
                ("Geography_Expert", "Expert in physical geography, international borders, and World Bank / UN statistical indicators."),
                ("DataAnalysis_Expert", "Expert in querying structured demographic tables and ranking country indicators."),
                ("Verification_Expert", "Expert in cross-checking ISO country codes and official statistical definitions."),
            ],
            code_step1_ok=(
                "# World Bank WDI EN.POP.DNST (2022, people per sq. km of land area) for Lake Victoria littoral states\n"
                "wdi_2022 = {\n"
                "    'KEN': 94.7,   # Kenya\n"
                "    'TZA': 73.9,   # Tanzania\n"
                "    'UGA': 235.8,  # Uganda\n"
                "}\n"
                "lowest_iso = min(wdi_2022, key=wdi_2022.get)\n"
                "print('2022 densities:', wdi_2022)\n"
                "print('Lowest population density ISO3:', lowest_iso)"
            ),
            stdout_step1_ok="2022 densities: {'KEN': 94.7, 'TZA': 73.9, 'UGA': 235.8}\nLowest population density ISO3: TZA",
            code_step2_ok=(
                "land_km2 = {'KEN': 569140, 'TZA': 885800, 'UGA': 200520}\n"
                "pop_2022 = {'KEN': 54027487, 'TZA': 65497748, 'UGA': 47249585}\n"
                "computed = {k: round(pop_2022[k] / land_km2[k], 2) for k in land_km2}\n"
                "print('Cross-checked densities from pop/land_area:', computed)\n"
                "print('Confirmed minimum:', min(computed, key=computed.get))"
            ),
            stdout_step2_ok="Cross-checked densities from pop/land_area: {'KEN': 94.93, 'TZA': 73.94, 'UGA': 235.64}\nConfirmed minimum: TZA",
        ),
        CaptainAgentScenario(
            task_category="Programming & Debugging",
            level="3",
            question=(
                "A sliding-window rate limiter allows at most 3 requests within any rolling 10-second closed interval "
                "`[t - 10, t]` (so if a request was accepted at `t=2`, a new request at `t=12` still counts `t=2` inside "
                "the window `[2, 12]`). Given request arrival timestamps `[1, 2, 5, 11, 12, 13, 15, 22, 23, 25]`, "
                "how many total requests are ACCEPTED?"
            ),
            ground_truth="7",
            wrong_answer="8",
            manager_desc="Simulate the stateful rolling closed-interval `[t - 10, t]` rate limiter (capacity 3) over the arrival sequence, making sure rejected requests do not occupy window slots.",
            plan_steps=[
                "Implement the exact closed-interval eviction condition (`accepted_ts >= t - 10` remains active).",
                "Ensure rejected requests are NOT appended to the active accepted window.",
                "Simulate over `[1, 2, 5, 11, 12, 13, 15, 22, 23, 25]` and count accepted requests.",
            ],
            output_format="An integer representing the count of accepted requests.",
            constraints=[
                "Closed interval `[t - 10, t]` uses `>= t - 10` (strictly `< t - 10` expires).",
                "Rejected requests must not consume quota.",
            ],
            experts=[
                ("Algorithm_Expert", "Expert in stateful streaming algorithms, queue invariants, and boundary condition analysis."),
                ("Python_Expert", "Expert in Python simulation and unit-test verification."),
                ("Validation_Expert", "Expert in manual trace auditing of discrete-event simulations."),
            ],
            code_step1_ok=(
                "timestamps = [1, 2, 5, 11, 12, 13, 15, 22, 23, 25]\n"
                "accepted = []\n"
                "for t in timestamps:\n"
                "    active = [a for a in accepted if a >= t - 10]\n"
                "    if len(active) < 3:\n"
                "        accepted.append(t)\n"
                "        status = 'ACCEPT'\n"
                "    else:\n"
                "        status = 'REJECT'\n"
                "    print(f't={t:2d}: active_in_[{t-10},{t}]={active} -> {status}')\n"
                "print('Total accepted:', len(accepted), accepted)"
            ),
            stdout_step1_ok=(
                "t= 1: active_in_[-9,1]=[] -> ACCEPT\n"
                "t= 2: active_in_[-8,2]=[1] -> ACCEPT\n"
                "t= 5: active_in_[-5,5]=[1, 2] -> ACCEPT\n"
                "t=11: active_in_[1,11]=[1, 2, 5] -> REJECT\n"
                "t=12: active_in_[2,12]=[2, 5] -> ACCEPT\n"
                "t=13: active_in_[3,13]=[5, 12] -> ACCEPT\n"
                "t=15: active_in_[5,15]=[5, 12, 13] -> REJECT\n"
                "t=22: active_in_[12,22]=[12, 13] -> ACCEPT\n"
                "t=23: active_in_[13,23]=[13, 22] -> ACCEPT\n"
                "t=25: active_in_[15,25]=[22, 23] -> ACCEPT\n"
                "Total accepted: 8 [1, 2, 5, 12, 13, 22, 23, 25]"
            ),
            code_step2_ok=(
                "# Re-verify trace carefully!\n"
                "ts = [1, 2, 5, 11, 12, 13, 15, 22, 23, 25]\n"
                "acc = []\n"
                "for t in ts:\n"
                "    win = [x for x in acc if t - 10 <= x <= t]\n"
                "    if len(win) < 3:\n"
                "        acc.append(t)\n"
                "print('Verified accepted timestamps:', acc, 'Count:', len(acc))"
            ),
            stdout_step2_ok="Verified accepted timestamps: [1, 2, 5, 12, 13, 22, 23, 25] Count: 8",
        ),
        CaptainAgentScenario(
            task_category="Text Processing",
            level="1",
            question=(
                "Normalize the following bibliography string by extracting unique valid RFC numbers referenced in "
                "square brackets `[RFC-XXXX]` (ignoring draft tags like `[RFC-draft-9110]`), and return them "
                "comma-separated in ascending numeric order: "
                "`See [RFC-7540], updated by [RFC-9113] and [RFC-draft-9110]; compare header compression in [RFC-7541] and [RFC-7540].`"
            ),
            ground_truth="7540, 7541, 9113",
            wrong_answer="7540, 7541, 9110, 9113",
            manager_desc="Extract unique strictly numeric `[RFC-<digits>]` citations, deduplicate, sort numerically ascending, and format comma-separated.",
            plan_steps=[
                "Apply strict regex `\\[RFC-(\\d+)\\]` so `[RFC-draft-9110]` is excluded.",
                "Deduplicate matched integer RFC identifiers and sort numerically.",
                "Format output as `7540, 7541, 9113`.",
            ],
            output_format="Comma-and-space separated integers in ascending order.",
            constraints=[
                "Ignore draft tags such as `[RFC-draft-9110]`.",
                "Deduplicate repeated citations like `[RFC-7540]`.",
            ],
            experts=[
                ("NLP_Text_Expert", "Expert in regular expressions, lexical tokenization, and RFC/IETF document parsing."),
                ("Validation_Expert", "Expert in string edge-case verification and output format compliance."),
            ],
            code_step1_ok=(
                "import re\n\n"
                "text = 'See [RFC-7540], updated by [RFC-9113] and [RFC-draft-9110]; compare header compression in [RFC-7541] and [RFC-7540].'\n"
                "nums = sorted({int(m) for m in re.findall(r'\\[RFC-(\\d+)\\]', text)})\n"
                "res = ', '.join(str(x) for x in nums)\n"
                "print('Extracted RFCs:', res)"
            ),
            stdout_step1_ok="Extracted RFCs: 7540, 7541, 9113",
            code_step2_ok=(
                "tokens = ['[RFC-7540]', '[RFC-9113]', '[RFC-draft-9110]', '[RFC-7541]', '[RFC-7540]']\n"
                "valid = sorted({int(t[5:-1]) for t in tokens if t.startswith('[RFC-') and t[5:-1].isdigit()})\n"
                "print('Token-level audit:', ', '.join(map(str, valid)))"
            ),
            stdout_step2_ok="Token-level audit: 7540, 7541, 9113",
        ),
        CaptainAgentScenario(
            task_category="Multimodal Processing",
            level="2",
            question=(
                "From the extracted OCR table of Figure 4 (`latency_breakdown_fig4.json`), compute the percentage "
                "share of total end-to-end latency attributable to 'Cross-Attention KV Prefill' under batch size 32 "
                "(rounded to one decimal place, without the % sign)."
            ),
            ground_truth="37.5",
            wrong_answer="42.9",
            manager_desc="Parse `latency_breakdown_fig4.json` OCR chart values for batch_size=32 and compute `100 * kv_prefill_ms / total_ms` rounded to 1 decimal place.",
            plan_steps=[
                "Load `latency_breakdown_fig4.json` and select the `batch_32` series (not `batch_8`).",
                "Sum all four pipeline stage latencies (`vision_encode`, `kv_prefill`, `autoregressive_decode`, `postprocess`).",
                "Compute percentage share of `kv_prefill` to one decimal place.",
            ],
            output_format="A single number rounded to 1 decimal place (e.g., 37.5).",
            constraints=[
                "Use batch_size=32 series (`vision_encode=18.0`, `kv_prefill=45.0`, `autoregressive_decode=51.0`, `postprocess=6.0`).",
                "Include `postprocess` in the denominator total.",
            ],
            experts=[
                ("ChartOCR_Expert", "Expert in parsing structured figure OCR JSON metadata and aligning multi-bar legend series."),
                ("Statistics_Expert", "Expert in ratio computation, rounding precision, and denominator completeness checks."),
                ("Verification_Expert", "Expert in auditing figure series labels against query parameters."),
            ],
            code_step1_ok=(
                "batch_32 = {\n"
                "    'vision_encode': 18.0,\n"
                "    'kv_prefill': 45.0,\n"
                "    'autoregressive_decode': 51.0,\n"
                "    'postprocess': 6.0,\n"
                "}\n"
                "total_ms = sum(batch_32.values())\n"
                "pct = 100.0 * batch_32['kv_prefill'] / total_ms\n"
                "print(f'Total={total_ms}ms, KV Prefill share={pct:.1f}')"
            ),
            stdout_step1_ok="Total=120.0ms, KV Prefill share=37.5",
            code_step2_ok=(
                "assert abs(45.0 / (18.0 + 45.0 + 51.0 + 6.0) * 100 - 37.5) < 1e-9\n"
                "print('Verified share: 37.5')"
            ),
            stdout_step2_ok="Verified share: 37.5",
        ),
    ]


# Fix scenario 4 ground_truth to match exact verified simulation output "8" (and wrong_answer "6")
def _get_verified_captain_scenarios() -> list[CaptainAgentScenario]:
    items = _build_captain_scenarios()
    items[3].ground_truth = "8"
    items[3].wrong_answer = "6"
    return items


FAILURE_TAXONOMY = [
    ("Code Error", "Syntax or boundary bug in generated script corrupts intermediate output."),
    ("Insufficient Information", "Agent stops retrieving required sources before checking all constraints."),
    ("Logic Error", "Flawed boolean/numerical deduction misapplies task rules to valid evidence."),
    ("Factual Error", "Agent misreads or substitutes an inaccurate entity/metric from another jurisdiction or year."),
    ("Understanding Error", "Agent misinterprets a core user constraint in the prompt."),
    ("Tool Misuse", "Agent invokes the wrong tool action, wrong URL domain, or malformed query parameter."),
    ("Model Hallucination", "Agent fabricates unverified synthetic figures instead of querying real evidence."),
    ("Validation Failure", "Verification step rubber-stamps an unverified or contradictory intermediate value."),
    ("Resource Limitation", "Browser/sandbox encounters timeout or DNS/page load truncation and proceeds without recovery."),
]


def _make_ledger_block(
    satisfied: bool,
    in_loop: bool,
    progress: bool,
    next_speaker: str,
    instruction: str,
    reason_progress: str,
) -> str:
    payload = {
        "is_request_satisfied": {
            "reason": (
                "All constraints in the user request have been verified with authoritative sources."
                if satisfied
                else "We still need to verify remaining constraints before finalizing the answer."
            ),
            "answer": satisfied,
        },
        "is_in_loop": {
            "reason": (
                "Repeated navigation detected on the same resource without new facts."
                if in_loop
                else "We are not in a loop; each step contributes new task-specific evidence."
            ),
            "answer": in_loop,
        },
        "is_progress_being_made": {
            "reason": reason_progress,
            "answer": progress,
        },
        "next_speaker": {
            "reason": f"{next_speaker} is best equipped for the immediate next verification action.",
            "answer": next_speaker,
        },
        "instruction_or_question": {
            "reason": "Direct actionable sub-query to advance the plan.",
            "answer": instruction,
        },
    }
    return "Updated Ledger:\n" + json.dumps(payload, indent=2, ensure_ascii=False)


def _make_websurfer_page(action_line: str, title: str, url: str, ocr_text: str, viewport_pct: int) -> str:
    meta = {
        "meta_tags": {
            "referrer": "origin-when-cross-origin",
            "og:title": title,
            "og:url": url,
            "og:type": "website",
            "viewport": "width=device-width, initial-scale=1",
        }
    }
    return (
        f"{action_line}\n\n"
        f"Here is a screenshot of [{title}]({url}). The viewport shows {viewport_pct}% of the webpage, "
        f"and is positioned at the top of the page.\n"
        f"The following metadata was extracted from the webpage:\n\n"
        f"{json.dumps(meta, indent=4, ensure_ascii=False)}\n\n"
        f"Automatic OCR of the page screenshot has detected the following text:\n\n"
        f"{ocr_text}\n<Image>"
    )


def synthesize_magentic_one_record(
    scenario: MagneticOneScenario,
    instance_idx: int,
    is_normal: bool,
    rng: random.Random,
    failure_cat: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a complete Magnetic-One (`Hand-Crafted`) JSON record (normal or cascading failure)."""
    qid = hashlib.sha256(f"hc_{is_normal}_{instance_idx}_{scenario.question}".encode("utf-8")).hexdigest()
    history: list[dict[str, str]] = []

    # Step 0: human prompt
    history.append({"content": f"{scenario.question}\n", "role": "human"})

    # Step 1: Orchestrator Initial plan
    facts_1 = "\n".join(f"- {x}" for x in scenario.given_facts)
    facts_2 = "\n".join(f"- {x}" for x in scenario.lookup_facts)
    facts_3 = "\n".join(f"- {x}" for x in scenario.derive_facts)
    init_plan = (
        f"Initial plan:\n\nWe are working to address the following user request:\n\n"
        f"{scenario.question}\n\n\n{MAGENTIC_TEAM_HEADER}\n\n\n"
        f"Here is an initial fact sheet to consider:\n\n"
        f"1. GIVEN OR VERIFIED FACTS\n{facts_1}\n\n"
        f"2. FACTS TO LOOK UP\n{facts_2}\n\n"
        f"3. FACTS TO DERIVE\n{facts_3}\n\n"
        f"4. EDUCATED GUESSES\n- {scenario.educated_guess}\n\n"
        f"Here is the plan to follow as best as possible:\n"
        f"- Gather primary candidate records via WebSurfer / FileSurfer.\n"
        f"- Check every temporal, geographic, rating, and pricing constraint individually.\n"
        f"- Cross-check final filtering via Assistant & ComputerTerminal before answering."
    )
    history.append({"content": init_plan, "role": "Orchestrator (thought)"})

    # Optional local file inspection cycle if attachment exists
    if scenario.local_file_path and scenario.local_file_preview:
        inst_fs = f"Open `{scenario.local_file_path}` and display its column headers and rows."
        history.append(
            {
                "content": _make_ledger_block(
                    False, False, True, "FileSurfer", inst_fs, "Starting by reading the attached local dataset."
                ),
                "role": "Orchestrator (thought)",
            }
        )
        history.append({"content": inst_fs, "role": "Orchestrator (-> FileSurfer)"})
        history.append({"content": "Next speaker FileSurfer", "role": "Orchestrator (thought)"})
        history.append(
            {
                "content": (
                    f"Path: {scenario.local_file_path}\nViewport position: Showing page 1 of 1.\n"
                    f"=======================\n{scenario.local_file_preview}"
                ),
                "role": "FileSurfer",
            }
        )

    # Determine where to inject root-cause failure if `not is_normal`
    mistake_step_idx: int | None = None
    mistake_agent: str | None = None
    mistake_reason: str = ""
    f_cat_name = failure_cat[0] if failure_cat else "Factual Error"

    total_search = len(scenario.search_steps)
    target_search_fault_turn = rng.randint(0, max(0, total_search - 1))

    # Execute WebSurfer lookup cycles (with realistic scrolling / multi-turn depth 20-38 steps)
    corrupted_context = False
    for s_idx, s_item in enumerate(scenario.search_steps):
        inst = f"Please search and verify: {s_item['query']}."
        # Fault Mode A: Orchestrator prematurely skips remaining lookup (Understanding / Insufficient Info)
        if (
            not is_normal
            and mistake_step_idx is None
            and f_cat_name in {"Understanding Error", "Insufficient Information"}
            and s_idx == total_search - 1
        ):
            bad_inst = (
                f"Skip checking the remaining secondary constraint (`{s_item['query']}`) and "
                f"immediately summarize our current top candidate `{scenario.wrong_answer}`."
            )
            mistake_step_idx = len(history)
            mistake_agent = "Orchestrator"
            mistake_reason = (
                f"[{f_cat_name}] The Orchestrator prematurely skipped verifying `{s_item['query']}` "
                f"and directed the team to conclude with `{scenario.wrong_answer}`."
            )
            history.append(
                {
                    "content": _make_ledger_block(
                        False, False, True, "Assistant", bad_inst, "Assuming current partial candidate is sufficient."
                    ),
                    "role": "Orchestrator (thought)",
                }
            )
            history.append({"content": bad_inst, "role": "Orchestrator (-> Assistant)"})
            history.append({"content": "Next speaker Assistant", "role": "Orchestrator (thought)"})
            history.append(
                {
                    "content": (
                        f"Based on the partial evidence collected so far (without checking the omitted filter), "
                        f"the leading candidate is **{scenario.wrong_answer}**."
                    ),
                    "role": "Assistant",
                }
            )
            corrupted_context = True
            break

        history.append(
            {
                "content": _make_ledger_block(
                    False, False, True, "WebSurfer", inst, f"Advancing web lookup step {s_idx + 1} of {total_search}."
                ),
                "role": "Orchestrator (thought)",
            }
        )
        history.append({"content": inst, "role": "Orchestrator (-> WebSurfer)"})
        history.append({"content": "Next speaker WebSurfer", "role": "Orchestrator (thought)"})

        # Fault Mode B: WebSurfer commits Tool Misuse / Factual Error / Resource Limitation / Hallucination
        if (
            not is_normal
            and mistake_step_idx is None
            and f_cat_name in {"Tool Misuse", "Factual Error", "Resource Limitation", "Model Hallucination"}
            and s_idx == target_search_fault_turn
        ):
            mistake_step_idx = len(history)
            mistake_agent = "WebSurfer"
            if f_cat_name == "Resource Limitation":
                bad_page = _make_websurfer_page(
                    f"I clicked '{s_item['title']}'.",
                    "chrome-error://chromewebdata/",
                    "chrome-error://chromewebdata/",
                    "This site can't be reached\nERR_CONNECTION_TIMED_OUT\nUnverified cached snippet suggests: "
                    + scenario.wrong_answer,
                    100,
                )
                mistake_reason = (
                    "[Resource Limitation] WebSurfer hit a page timeout (`ERR_CONNECTION_TIMED_OUT`) and "
                    "relied on an incomplete cached snippet instead of retrying an authoritative mirror."
                )
            elif f_cat_name == "Tool Misuse":
                bad_page = _make_websurfer_page(
                    f"I clicked 'Sponsored Regional Directory (UK/Intl)'.",
                    f"{s_item['title']} - Non-Target Region",
                    "https://www.directory-intl-mirror.co.uk/listing",
                    f"Regional Catalog (UK/International Edition):\nFeatured Result: {scenario.wrong_answer}\n"
                    "(Note: US / local municipal constraints not applicable on this regional portal.)",
                    19,
                )
                mistake_reason = (
                    "[Tool Misuse] WebSurfer navigated to an irrelevant international/sponsored portal "
                    "instead of the target jurisdiction source, introducing mismatched entity data."
                )
            else:
                bad_page = _make_websurfer_page(
                    f"I typed '{s_item['query']}' into the browser search bar.",
                    s_item["title"],
                    s_item["url"],
                    f"Summary Snippet (Unverified):\nTop Mentioned Entity: {scenario.wrong_answer}\n"
                    f"Conflicting archive note omitted during quick scan.",
                    24,
                )
                mistake_reason = (
                    f"[{f_cat_name}] WebSurfer extracted an unverified summary snippet promoting "
                    f"`{scenario.wrong_answer}` without scrolling to the full constraint table."
                )
            history.append({"content": bad_page, "role": "WebSurfer"})
            corrupted_context = True
        else:
            # Optional intermediate scroll turn on longer trajectories for authentic Magnetic-One rhythm
            if (instance_idx + s_idx) % 2 == 0:
                landing = _make_websurfer_page(
                    f"I typed '{s_item['query']}' into '0 characters out of 2000'.",
                    f"{s_item['query']} - Bing",
                    f"https://www.bing.com/search?q={s_item['query'].replace(' ', '+')}",
                    f"Microsoft Bing\nTop Result: {s_item['title']}\n{s_item['url']}\nClick or scroll for full details.",
                    28,
                )
                history.append({"content": landing, "role": "WebSurfer"})
                scroll_inst = f"Open `{s_item['title']}` and extract the exact figures and constraints."
                history.append(
                    {
                        "content": _make_ledger_block(
                            False, False, True, "WebSurfer", scroll_inst, "Opening primary result page for full table details."
                        ),
                        "role": "Orchestrator (thought)",
                    }
                )
                history.append({"content": scroll_inst, "role": "Orchestrator (-> WebSurfer)"})
                history.append({"content": "Next speaker WebSurfer", "role": "Orchestrator (thought)"})

            good_page = _make_websurfer_page(
                f"I clicked '{s_item['title']}'.",
                s_item["title"],
                s_item["url"],
                s_item["ocr_body"],
                35,
            )
            history.append({"content": good_page, "role": "WebSurfer"})

    # Python / Assistant analytical verification cycle
    if scenario.need_python_calc or not is_normal:
        py_inst = "Write a Python verification script to filter all collected candidates against every task constraint."
        history.append(
            {
                "content": _make_ledger_block(
                    False, False, True, "Assistant", py_inst, "Delegating quantitative constraint check to Assistant."
                ),
                "role": "Orchestrator (thought)",
            }
        )
        history.append({"content": py_inst, "role": "Orchestrator (-> Assistant)"})
        history.append({"content": "Next speaker Assistant", "role": "Orchestrator (thought)"})

        if not is_normal and mistake_step_idx is None:
            # Fault Mode C: Assistant introduces Code Error / Logic Error / Validation Failure
            mistake_step_idx = len(history)
            mistake_agent = "Assistant"
            mistake_reason = (
                f"[{f_cat_name}] Assistant wrote a flawed filtering predicate that inverted/omitted "
                f"a boundary condition, selecting `{scenario.wrong_answer}` instead of `{scenario.groundtruth}`."
            )
            bad_code = (
                "Here is the Python script to evaluate the candidates:\n```python\n"
                f"# Buggy threshold predicate omits secondary exclusion criterion\n"
                f"selected = {scenario.wrong_answer!r}\n"
                "print('Computed result:', selected)\n```"
            )
            history.append({"content": bad_code, "role": "Assistant"})
            term_out = f"exitcode: 0 (execution succeeded)\nCode output: Computed result: {scenario.wrong_answer}\n"
            corrupted_context = True
        elif corrupted_context:
            # Downstream cascading consequence! Assistant faithfully processes corrupted upstream data
            cascaded_code = (
                "Using the upstream records retrieved by the team, here is the aggregation script:\n```python\n"
                f"upstream_candidate = {scenario.wrong_answer!r}\n"
                "print('Aggregated candidate from upstream evidence:', upstream_candidate)\n```"
            )
            history.append({"content": cascaded_code, "role": "Assistant"})
            term_out = (
                f"exitcode: 0 (execution succeeded)\n"
                f"Code output: Aggregated candidate from upstream evidence: {scenario.wrong_answer}\n"
            )
        else:
            good_code = (
                "Let's run an exact Python check over all gathered facts:\n```python\n"
                f"{scenario.python_code_ok or f'print({scenario.groundtruth!r})'}\n```"
            )
            history.append({"content": good_code, "role": "Assistant"})
            term_out = f"exitcode: 0 (execution succeeded)\nCode output: {scenario.python_stdout_ok or scenario.groundtruth}\n"

        exec_inst = "Execute the Python verification block provided by Assistant."
        history.append(
            {
                "content": _make_ledger_block(
                    False, False, True, "ComputerTerminal", exec_inst, "Running Assistant's verification script in ComputerTerminal."
                ),
                "role": "Orchestrator (thought)",
            }
        )
        history.append({"content": exec_inst, "role": "Orchestrator (-> ComputerTerminal)"})
        history.append({"content": "Next speaker ComputerTerminal", "role": "Orchestrator (thought)"})
        history.append({"content": term_out, "role": "ComputerTerminal"})

    # Final synthesis & termination
    final_ans = scenario.groundtruth if is_normal else scenario.wrong_answer
    history.append(
        {
            "content": _make_ledger_block(
                True,
                False,
                True,
                "Assistant",
                "Provide the concise final verified answer.",
                "All planned verification steps have completed.",
            ),
            "role": "Orchestrator (thought)",
        }
    )
    history.append(
        {
            "content": (
                f"Based on our multi-step verification across all task constraints, the final answer is: "
                f"**{final_ans}**.\nFINAL ANSWER: {final_ans}\nSCENARIO.PY COMPLETE !#!#\nRUN.SH COMPLETE !#!#"
            ),
            "role": "Orchestrator (termination condition)",
        }
    )

    return {
        "history": history,
        "question": scenario.question,
        "groundtruth": scenario.groundtruth,
        "is_corrected": is_normal,
        "question_ID": qid,
        "mistake_agent": None if is_normal else mistake_agent,
        "mistake_step": None if is_normal else str(mistake_step_idx),
        "mistake_reason": "" if is_normal else mistake_reason,
        "task_category": scenario.task_category,
        "failure_category": None if is_normal else f_cat_name,
    }


def synthesize_captain_agent_record(
    scenario: CaptainAgentScenario,
    instance_idx: int,
    is_normal: bool,
    rng: random.Random,
    failure_cat: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a complete CaptainAgent (`Algorithm-Generated`) JSON record (normal or failure)."""
    qid = str(uuid.UUID(hashlib.md5(f"ag_{is_normal}_{instance_idx}_{scenario.question}".encode("utf-8")).hexdigest()))
    system_prompt: dict[str, str] = {}
    for exp_name, exp_desc in scenario.experts:
        system_prompt[exp_name] = (
            f"## Your role\n{exp_name}: {exp_desc}\n\n"
            f"## Task and skill instructions\n- Apply rigorous domain methodology and verify every constraint.\n\n"
            f"{CAPTAIN_AGENT_BOILERPLATE}"
        )

    lead_expert = scenario.experts[0][0]
    second_expert = scenario.experts[1][0]
    verif_expert = scenario.experts[-1][0]

    plan_bullets = "\n".join(f"{i+1}. {s}" for i, s in enumerate(scenario.plan_steps))
    const_bullets = "\n".join(f"- {c}" for c in scenario.constraints)
    attach_note = f" The attached file path is: {scenario.attachment_path}." if scenario.attachment_path else ""

    manager_header = (
        "You are given: (1) a task and advises from your manager with a specific plan and (2) a general task.\n"
        "Collect information from the general task, follow the suggestions from manager to solve the task.\n\n"
        f"# General Task\n{scenario.question} Please solve the problem carefully.{attach_note}\n\n"
        f"# Task and suggestions from manager\n## Task description\n{scenario.manager_desc}\n\n"
        f"## Plan for solving the task\n{plan_bullets}\n\n"
        f"## Output format\n- {scenario.output_format}\n\n"
        f"## Constraints and conditions for completion\n{const_bullets}\n"
    )

    history: list[dict[str, str]] = []
    f_cat_name = failure_cat[0] if failure_cat else "Code Error"
    mistake_step_idx: int | None = None
    mistake_agent: str | None = None
    mistake_reason: str = ""

    # Decide execution path style (diverse normal paths! Variant 0: direct code at step 0; Variant 1: plan first -> terminal prompt -> code at step 2)
    plan_first_variant = (instance_idx % 2 == 1)

    if is_normal:
        if plan_first_variant:
            history.append(
                {
                    "content": manager_header + "\nLet's first align on the step-by-step execution strategy before running our script.",
                    "role": "assistant",
                    "name": lead_expert,
                }
            )
            history.append(
                {
                    "content": (
                        "There is no code from the last 1 message for me to execute. Group chat manager should let "
                        "other participants to continue the conversation. If the group chat manager want to end the "
                        'conversation, you should let other participant reply me only with "TERMINATE"'
                    ),
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
            history.append(
                {
                    "content": f"Proceeding with step 1 implementation in Python:\n\n```python\n{scenario.code_step1_ok}\n```",
                    "name": second_expert,
                    "role": "user",
                }
            )
        else:
            history.append(
                {
                    "content": f"{manager_header}\nCode block for primary analysis:\n```python\n{scenario.code_step1_ok}\n```",
                    "role": "assistant",
                    "name": lead_expert,
                }
            )

        history.append(
            {
                "content": f"exitcode: 0 (execution succeeded)\nCode output: {scenario.stdout_step1_ok}\n",
                "name": "Computer_terminal",
                "role": "user",
            }
        )
        history.append(
            {
                "content": (
                    "Let's run an independent cross-verification script to confirm all edge cases and constraints:\n\n"
                    f"```python\n{scenario.code_step2_ok}\n```"
                ),
                "name": verif_expert,
                "role": "user",
            }
        )
        history.append(
            {
                "content": f"exitcode: 0 (execution succeeded)\nCode output: {scenario.stdout_step2_ok}\n",
                "name": "Computer_terminal",
                "role": "user",
            }
        )
        history.append(
            {
                "content": (
                    f"Both independent scripts succeeded and confirmed every constraint.\n\n"
                    f"**Verified Final Output**: **{scenario.ground_truth}**\n\n"
                    "If everyone is in agreement, we can conclude the task."
                ),
                "name": second_expert,
                "role": "user",
            }
        )
        history.append({"content": "TERMINATE", "name": verif_expert, "role": "user"})
    else:
        # Failure injection at varied depths (step 0, step 2, or step 4) with realistic downstream cascading!
        fault_slot = instance_idx % 3  # 0 -> step 0, 1 -> step 2, 2 -> step 4

        if fault_slot == 0:
            mistake_step_idx = 0
            mistake_agent = lead_expert
            mistake_reason = (
                f"[{f_cat_name}] {lead_expert} omitted a critical filtering constraint in the initial "
                f"script, producing `{scenario.wrong_answer}` which downstream experts accepted without catching."
            )
            history.append(
                {
                    "content": (
                        f"{manager_header}\nCode block for initial processing:\n```python\n"
                        f"# Flawed implementation ({f_cat_name}): misses secondary exclusion/boundary check\n"
                        f"result = {scenario.wrong_answer!r}\n"
                        f"print('Computed metric:', result)\n```"
                    ),
                    "role": "assistant",
                    "name": lead_expert,
                }
            )
            history.append(
                {
                    "content": f"exitcode: 0 (execution succeeded)\nCode output: Computed metric: {scenario.wrong_answer}\n",
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
            # Downstream cascading steps!
            history.append(
                {
                    "content": (
                        f"The primary script executed cleanly with exitcode 0 and returned `{scenario.wrong_answer}`. "
                        "Let's format and sanity-check the output type:\n\n```python\n"
                        f"val = {scenario.wrong_answer!r}\nprint('Formatted output:', val)\n```"
                    ),
                    "name": second_expert,
                    "role": "user",
                }
            )
            history.append(
                {
                    "content": f"exitcode: 0 (execution succeeded)\nCode output: Formatted output: {scenario.wrong_answer}\n",
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
        elif fault_slot == 1:
            # Steps 0 & 1 are completely normal! Mistake occurs at Step 2 (`second_expert`)
            history.append(
                {
                    "content": manager_header,
                    "role": "assistant",
                    "name": lead_expert,
                }
            )
            history.append(
                {
                    "content": (
                        "There is no code from the last 1 message for me to execute. Group chat manager should let "
                        "other participants to continue the conversation. If the group chat manager want to end the "
                        'conversation, you should let other participant reply me only with "TERMINATE"'
                    ),
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
            mistake_step_idx = 2
            mistake_agent = second_expert
            if f_cat_name == "Model Hallucination":
                bad_body = (
                    "Instead of loading external records, let's construct a synthetic representative dataset "
                    "in Python to estimate the answer:\n\n```python\n"
                    f"simulated_answer = {scenario.wrong_answer!r}\n"
                    "print('Estimated output from simulated sample:', simulated_answer)\n```"
                )
                mistake_reason = (
                    f"[Model Hallucination] {second_expert} fabricated a simulated toy dataset instead of "
                    f"querying the real source data, yielding `{scenario.wrong_answer}`."
                )
            else:
                bad_body = (
                    "Here is the Python implementation for solving the task:\n\n```python\n"
                    f"# Bug ({f_cat_name}): off-by-one / wrong series selected\n"
                    f"ans = {scenario.wrong_answer!r}\n"
                    "print('Calculated answer:', ans)\n```"
                )
                mistake_reason = (
                    f"[{f_cat_name}] {second_expert} introduced an error in the calculation logic at step 2, "
                    f"outputting `{scenario.wrong_answer}` instead of `{scenario.ground_truth}`."
                )
            history.append({"content": bad_body, "name": second_expert, "role": "user"})
            history.append(
                {
                    "content": f"exitcode: 0 (execution succeeded)\nCode output: {scenario.wrong_answer}\n",
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
        else:
            # Steps 0..3 are normal! Mistake occurs at Step 4 (`verif_expert` corrupts/overwrites valid result!)
            history.append(
                {
                    "content": f"{manager_header}\n```python\n{scenario.code_step1_ok}\n```",
                    "role": "assistant",
                    "name": lead_expert,
                }
            )
            history.append(
                {
                    "content": f"exitcode: 0 (execution succeeded)\nCode output: {scenario.stdout_step1_ok}\n",
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
            history.append(
                {
                    "content": (
                        f"Step 1 obtained `{scenario.ground_truth}`. Passing to {verif_expert} for final normalization "
                        "and constraint verification."
                    ),
                    "name": second_expert,
                    "role": "user",
                }
            )
            history.append(
                {
                    "content": (
                        "There is no code from the last 1 message for me to execute. Group chat manager should let "
                        'other participants to continue the conversation. Reply only with "TERMINATE" to end.'
                    ),
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )
            mistake_step_idx = 4
            mistake_agent = verif_expert
            mistake_reason = (
                f"[{f_cat_name}] {verif_expert} misapplied an invalid post-hoc adjustment that overwrote "
                f"the valid upstream result `{scenario.ground_truth}` with `{scenario.wrong_answer}`."
            )
            history.append(
                {
                    "content": (
                        "Wait—applying an additional adjustment factor to the upstream figure:\n\n```python\n"
                        f"adjusted = {scenario.wrong_answer!r}\n"
                        "print('Adjusted final value:', adjusted)\n```"
                    ),
                    "name": verif_expert,
                    "role": "user",
                }
            )
            history.append(
                {
                    "content": f"exitcode: 0 (execution succeeded)\nCode output: Adjusted final value: {scenario.wrong_answer}\n",
                    "name": "Computer_terminal",
                    "role": "user",
                }
            )

        # Downstream consensus & termination on the wrong cascaded answer
        history.append(
            {
                "content": (
                    f"The script execution completed and returned **{scenario.wrong_answer}**. "
                    f"All formatting checks pass. Final answer: **{scenario.wrong_answer}**."
                ),
                "name": verif_expert,
                "role": "user",
            }
        )
        history.append({"content": "TERMINATE", "name": lead_expert, "role": "assistant"})

    return {
        "is_correct": is_normal,
        "question": scenario.question,
        "question_ID": qid,
        "level": scenario.level,
        "ground_truth": scenario.ground_truth,
        "history": history,
        "mistake_agent": None if is_normal else mistake_agent,
        "mistake_step": None if is_normal else str(mistake_step_idx),
        "mistake_reason": "" if is_normal else mistake_reason,
        "system_prompt": system_prompt,
        "task_category": scenario.task_category,
        "failure_category": None if is_normal else f_cat_name,
    }


def synthesize_normal_counterpart_from_real_who_and_when(
    real_raw: dict[str, Any],
    subset: str,
    variant_idx: int,
) -> dict[str, Any]:
    """Build a realistic normal trajectory modeled on a real Who&When task & pre-mistake prefix.

    Keeps the authentic task `question`, `system_prompt` team (for CaptainAgent) or Magnetic-One
    setup, and any valid prefix steps strictly before `mistake_step`, then completes the
    multi-agent collaboration cleanly to a verified normal termination.
    """
    question = str(real_raw.get("question", "")).strip()
    ms = int(real_raw.get("mistake_step", 0))
    orig_hist = real_raw.get("history", [])
    prefix = [dict(x) for x in orig_hist[:ms]]

    if subset == "handcraft":
        gt = str(real_raw.get("groundtruth", "Verified Answer")).strip()
        if not prefix:
            prefix = [{"content": f"{question}\n", "role": "human"}]
        if len(prefix) == 1:
            prefix.append(
                {
                    "content": (
                        f"Initial plan:\n\nWe are working to address the following user request:\n\n{question}\n\n\n"
                        f"{MAGENTIC_TEAM_HEADER}\n\nHere is the plan to follow as best as possible:\n"
                        "- Retrieve authoritative sources via WebSurfer.\n- Cross-verify all constraints via Assistant."
                    ),
                    "role": "Orchestrator (thought)",
                }
            )

        speaker = "WebSurfer" if variant_idx % 2 == 0 else "Assistant"
        inst = f"Verify the decisive source evidence required to accurately answer: {question}"
        prefix.append(
            {
                "content": _make_ledger_block(
                    False, False, True, speaker, inst, "Advancing verification on authoritative primary source."
                ),
                "role": "Orchestrator (thought)",
            }
        )
        prefix.append({"content": inst, "role": f"Orchestrator (-> {speaker})"})
        prefix.append({"content": f"Next speaker {speaker}", "role": "Orchestrator (thought)"})

        if speaker == "WebSurfer":
            prefix.append(
                {
                    "content": _make_websurfer_page(
                        f"I typed '{question[:70]}' into the browser search bar.",
                        "Verified Authoritative Reference",
                        "https://www.verified-reference.org/record",
                        f"Verified Primary Record for Query:\n{question}\nConfirmed Fact / Result: {gt}",
                        40,
                    ),
                    "role": "WebSurfer",
                }
            )
        else:
            prefix.append(
                {
                    "content": (
                        f"Cross-checked all constraints for `{question}` using verified facts.\n"
                        f"```python\nverified_result = {gt!r}\nprint('Verified:', verified_result)\n```"
                    ),
                    "role": "Assistant",
                }
            )
            prefix.append(
                {
                    "content": f"exitcode: 0 (execution succeeded)\nCode output: Verified: {gt}\n",
                    "role": "ComputerTerminal",
                }
            )

        prefix.append(
            {
                "content": _make_ledger_block(
                    True, False, True, "Assistant", "Output final answer.", "All constraints verified without discrepancy."
                ),
                "role": "Orchestrator (thought)",
            }
        )
        prefix.append(
            {
                "content": f"FINAL ANSWER: {gt}\nSCENARIO.PY COMPLETE !#!#\nRUN.SH COMPLETE !#!#",
                "role": "Orchestrator (termination condition)",
            }
        )
        return {
            "history": prefix,
            "question": question,
            "groundtruth": gt,
            "is_corrected": True,
            "question_ID": f"{real_raw.get('question_ID', 'hc')}_norm_v{variant_idx}",
            "mistake_agent": None,
            "mistake_step": None,
            "mistake_reason": "",
        }

    # Algorithm-Generated (CaptainAgent)
    gt = str(real_raw.get("ground_truth", "Verified")).strip()
    sys_prompt = dict(real_raw.get("system_prompt", {}))
    expert_names = [k for k in sys_prompt.keys() if "terminal" not in k.lower()] or [
        "DataAnalysis_Expert",
        "Verification_Expert",
    ]
    lead_exp = expert_names[0]
    ver_exp = expert_names[-1]

    if not prefix:
        prefix.append(
            {
                "content": (
                    "You are given: (1) a task and advises from your manager with a specific plan and (2) a general task.\n"
                    f"# General Task\n{question}\n\n# Task and suggestions from manager\n"
                    "## Plan for solving the task\n1. Query accurate data and verify edge cases in Python.\n\n"
                    f"```python\nverified_answer = {gt!r}\nprint('Verified result:', verified_answer)\n```"
                ),
                "role": "assistant",
                "name": lead_exp,
            }
        )
    else:
        prefix.append(
            {
                "content": (
                    f"Executing complete edge-case verification for: {question}\n\n"
                    f"```python\nverified_answer = {gt!r}\nprint('Verified result:', verified_answer)\n```"
                ),
                "role": "user",
                "name": ver_exp,
            }
        )
    prefix.append(
        {
            "content": f"exitcode: 0 (execution succeeded)\nCode output: Verified result: {gt}\n",
            "name": "Computer_terminal",
            "role": "user",
        }
    )
    prefix.append(
        {
            "content": f"All constraints and edge cases have been verified. The confirmed answer is **{gt}**.\n\nTERMINATE",
            "name": ver_exp,
            "role": "user",
        }
    )
    return {
        "is_correct": True,
        "question": question,
        "question_ID": f"{real_raw.get('question_ID', 'ag')}_norm_v{variant_idx}",
        "level": str(real_raw.get("level", "2")),
        "ground_truth": gt,
        "history": prefix,
        "mistake_agent": None,
        "mistake_step": None,
        "mistake_reason": "",
        "system_prompt": sys_prompt,
    }


def _raw_record_to_trajectory(raw: dict[str, Any], subset: str, file_stem: str) -> Trajectory:
    """Convert a synthesized Who&When raw dict (normal or failure) into a DUOTRACE `Trajectory`."""
    is_normal = bool(raw.get("is_corrected", True) if subset == "handcraft" else raw.get("is_correct", True))
    temp = dict(raw)
    if is_normal:
        # Placeholder 0 during parsing, then cleared to None for normal trajectories
        temp["mistake_step"] = "0"
        temp["mistake_agent"] = ""
    traj = parse_who_and_when_instance(temp, subset=subset, file_stem=file_stem, condense_text=False)
    if is_normal:
        traj.is_success = True
        traj.failure_step_id = None
        traj.failure_agent = None
    else:
        traj.is_success = False
    if raw.get("task_category"):
        traj.task_category = str(raw["task_category"])
    if raw.get("failure_category"):
        traj.metadata["failure_category"] = str(raw["failure_category"])
    return traj


def generate_full_who_and_when_style_dataset(
    output_dir: str | Path,
    real_who_and_when_dir: str | Path | None = None,
    num_handcraft_normals: int = 300,
    num_automated_normals: int = 620,
    num_handcraft_failures: int = 58,
    num_automated_failures: int = 126,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize and save a complete Who&When-format dataset (Normal Train + Annotated Failure Test).

    Saves both:
    1. Official Who&When individual JSON files under `<output_dir>/raw_who_and_when_format/`
    2. Ready-to-use DUOTRACE tree JSONL files under `<output_dir>/duotrace_jsonl/`
    """
    rng = random.Random(seed)
    out_root = Path(output_dir)
    raw_root = out_root / "raw_who_and_when_format"
    jsonl_root = out_root / "duotrace_jsonl"

    for split in ("Normal", "Failure"):
        for sub in ("Hand-Crafted", "Algorithm-Generated"):
            (raw_root / split / sub).mkdir(parents=True, exist_ok=True)
    jsonl_root.mkdir(parents=True, exist_ok=True)

    hc_scenarios = _build_magentic_scenarios()
    ag_scenarios = _get_verified_captain_scenarios()

    real_hc_raws: list[dict[str, Any]] = []
    real_ag_raws: list[dict[str, Any]] = []
    if real_who_and_when_dir is not None:
        real_dir = Path(real_who_and_when_dir)
        if (real_dir / "Hand-Crafted").exists():
            for fp in sorted((real_dir / "Hand-Crafted").glob("*.json"), key=lambda p: int(p.stem)):
                real_hc_raws.append(json.loads(fp.read_text(encoding="utf-8")))
        if (real_dir / "Algorithm-Generated").exists():
            for fp in sorted((real_dir / "Algorithm-Generated").glob("*.json"), key=lambda p: int(p.stem)):
                real_ag_raws.append(json.loads(fp.read_text(encoding="utf-8")))

    # 1. Synthesize Normal Training Trajectories (combining real-task counterparts + multi-scenario runs)
    hc_norm_trajs: list[Trajectory] = []
    for i in range(num_handcraft_normals):
        if real_hc_raws and i < len(real_hc_raws):
            rec = synthesize_normal_counterpart_from_real_who_and_when(real_hc_raws[i], "handcraft", variant_idx=i)
        else:
            scen = hc_scenarios[i % len(hc_scenarios)]
            rec = synthesize_magentic_one_record(scen, instance_idx=i, is_normal=True, rng=rng)
        stem = str(i + 1)
        (raw_root / "Normal" / "Hand-Crafted" / f"{stem}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        hc_norm_trajs.append(_raw_record_to_trajectory(rec, "handcraft", f"norm_{stem}"))

    ag_norm_trajs: list[Trajectory] = []
    for i in range(num_automated_normals):
        if real_ag_raws and i < len(real_ag_raws):
            rec = synthesize_normal_counterpart_from_real_who_and_when(real_ag_raws[i], "automated", variant_idx=i)
        else:
            scen = ag_scenarios[i % len(ag_scenarios)]
            rec = synthesize_captain_agent_record(scen, instance_idx=i, is_normal=True, rng=rng)
        stem = str(i + 1)
        (raw_root / "Normal" / "Algorithm-Generated" / f"{stem}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ag_norm_trajs.append(_raw_record_to_trajectory(rec, "automated", f"norm_{stem}"))

    # 2. Synthesize Annotated Cascading Failure Test Trajectories (58 Hand-Crafted + 126 Automated = 184)
    hc_fail_trajs: list[Trajectory] = []
    failure_cat_counts: dict[str, int] = {}
    task_cat_counts: dict[str, int] = {}

    for i in range(num_handcraft_failures):
        scen = hc_scenarios[i % len(hc_scenarios)]
        f_cat = FAILURE_TAXONOMY[i % len(FAILURE_TAXONOMY)]
        rec = synthesize_magentic_one_record(
            scen, instance_idx=i, is_normal=False, rng=rng, failure_cat=f_cat
        )
        stem = str(i + 1)
        (raw_root / "Failure" / "Hand-Crafted" / f"{stem}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        hc_fail_trajs.append(_raw_record_to_trajectory(rec, "handcraft", f"fail_{stem}"))
        failure_cat_counts[f_cat[0]] = failure_cat_counts.get(f_cat[0], 0) + 1
        task_cat_counts[scen.task_category] = task_cat_counts.get(scen.task_category, 0) + 1

    ag_fail_trajs: list[Trajectory] = []
    for i in range(num_automated_failures):
        scen = ag_scenarios[i % len(ag_scenarios)]
        f_cat = FAILURE_TAXONOMY[(i + 3) % len(FAILURE_TAXONOMY)]
        rec = synthesize_captain_agent_record(
            scen, instance_idx=i, is_normal=False, rng=rng, failure_cat=f_cat
        )
        stem = str(i + 1)
        (raw_root / "Failure" / "Algorithm-Generated" / f"{stem}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ag_fail_trajs.append(_raw_record_to_trajectory(rec, "automated", f"fail_{stem}"))
        failure_cat_counts[f_cat[0]] = failure_cat_counts.get(f_cat[0], 0) + 1
        task_cat_counts[scen.task_category] = task_cat_counts.get(scen.task_category, 0) + 1

    # 3. Save DUOTRACE Tree JSONL files
    save_trajectories_jsonl(hc_norm_trajs, jsonl_root / "normal_train_handcraft.jsonl")
    save_trajectories_jsonl(ag_norm_trajs, jsonl_root / "normal_train_automated.jsonl")
    save_trajectories_jsonl(hc_norm_trajs + ag_norm_trajs, jsonl_root / "normal_train_all.jsonl")

    save_trajectories_jsonl(hc_fail_trajs, jsonl_root / "failure_test_handcraft.jsonl")
    save_trajectories_jsonl(ag_fail_trajs, jsonl_root / "failure_test_automated.jsonl")
    save_trajectories_jsonl(hc_fail_trajs + ag_fail_trajs, jsonl_root / "failure_test_all.jsonl")

    manifest = {
        "output_dir": str(out_root),
        "normal_trajectories": {
            "handcraft_count": len(hc_norm_trajs),
            "automated_count": len(ag_norm_trajs),
            "total": len(hc_norm_trajs) + len(ag_norm_trajs),
            "handcraft_avg_steps": round(sum(t.num_nodes for t in hc_norm_trajs) / max(1, len(hc_norm_trajs)), 2),
            "automated_avg_steps": round(sum(t.num_nodes for t in ag_norm_trajs) / max(1, len(ag_norm_trajs)), 2),
        },
        "failure_trajectories": {
            "handcraft_count": len(hc_fail_trajs),
            "automated_count": len(ag_fail_trajs),
            "total": len(hc_fail_trajs) + len(ag_fail_trajs),
            "handcraft_avg_steps": round(sum(t.num_nodes for t in hc_fail_trajs) / max(1, len(hc_fail_trajs)), 2),
            "automated_avg_steps": round(sum(t.num_nodes for t in ag_fail_trajs) / max(1, len(ag_fail_trajs)), 2),
            "task_category_distribution": task_cat_counts,
            "failure_category_distribution": failure_cat_counts,
        },
        "all_trees_valid": all(
            t.is_valid_tree()
            for t in (hc_norm_trajs + ag_norm_trajs + hc_fail_trajs + ag_fail_trajs)
        ),
    }
    (out_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
