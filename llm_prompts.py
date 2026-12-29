"""Native Benchmark-Style Trajectory Prompts & Post-Generation Outcome Verification Prompt
for SWE-bench, VitaBench, and WebArena.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchmarkSeedTask:
    benchmark: str           # "swebench" | "vitabench" | "webarena"
    task_id: str
    task_category: str
    question: str
    context: str
    reference_answer: str    # Used ONLY for post-generation Outcome Verification


# ---------------------------------------------------------------------------
# 1. Benchmark Task Expansion Prompt (SWE-bench / VitaBench / WebArena)
# ---------------------------------------------------------------------------
TASK_EXPANSION_PROMPT = """You are a benchmark task designer creating realistic, self-contained multi-agent tasks modeled after {benchmark_upper}.

Benchmark description:
{benchmark_desc}

Example seed tasks:
{seed_examples}

Generate {count} brand-new, diverse, realistic tasks in JSON array format.
Each item MUST have:
- "task_id": unique short string (e.g. "{benchmark}_gen_001")
- "task_category": one of ["Information Retrieval", "Math & Logic Reasoning", "Data Analysis", "Multimodal Processing", "Programming & Debugging", "Text Processing"]
- "question": detailed, unambiguous user task requiring multi-step investigation, tool use, and verification
- "context": concrete environment/repo/site/file context available to the agents (NO answer leakage)
- "reference_answer": concise expected outcome or verification criterion (used ONLY for post-generation verification)

Output ONLY a valid JSON array with no markdown fences or extra commentary."""


# ---------------------------------------------------------------------------
# 2. Native Benchmark-Style Trajectory Prompts
#    - SWE-bench : SWE-agent / OpenHands ReAct shell & editor trajectory
#    - VitaBench : Multi-turn interactive tool-calling JSON trajectory
#    - WebArena  : Accessibility-tree browser observation-action trajectory
# ---------------------------------------------------------------------------
NATIVE_SWEBENCH_SYSTEM_PROMPT = """You are a coding-agent execution trace simulator reproducing the native trajectory schema of SWE-bench / SWE-agent (ReAct software engineering loop).
Output a single JSON object with keys:
- "instance_id": string
- "repo": string (e.g. "django/django")
- "problem_statement": string
- "trajectory": JSON array of 22 to 32 execution steps. Each step MUST have:
  {
    "step_id": int (0-indexed),
    "parent_step_id": int or null (null for root step 0; for subtasks/retries point to the invoking diagnostic or edit step),
    "agent": "CodingAgent" | "TestRunner" | "CodeReviewer",
    "action_type": "bash" | "open_file" | "search_repo" | "edit_file" | "run_pytest" | "git_diff" | "submit",
    "thought": "<concise engineering reasoning>",
    "action": "<exact command or file edit specification>",
    "observation": "<realistic terminal stdout/stderr, file lines, or pytest summary>"
  }
- "final_patch_summary": string

Strict logical rules:
1. Follow a realistic engineering workflow: reproduce failing test -> search codebase -> inspect source & related tests -> identify root cause -> apply minimal edit -> run targeted tests -> check edge cases & regressions -> inspect `git diff` -> `submit`.
2. Every `thought` and `action` MUST logically follow the previous `observation`.
3. Output ONLY a valid JSON object with no markdown fences."""


NATIVE_VITABENCH_SYSTEM_PROMPT = """You are an interactive service-agent trajectory simulator reproducing the native schema of VitaBench (multi-turn user + tool-calling environment for real-world life/business tasks).
Output a single JSON object with keys:
- "task_id": string
- "domain": "dining" | "travel" | "delivery" | "shopping" | "calendar",
- "user_profile": {"budget": "...", "preferences": [...], "constraints": [...]},
- "trajectory": JSON array of 20 to 28 steps. Each step MUST have:
  {
    "step_id": int (0-indexed),
    "parent_step_id": int or null,
    "role": "user" | "assistant" | "tool",
    "agent": "UserSimulator" | "VitaAssistant" | "<ToolAPIName>",
    "tool_name": string or null (e.g. "search_restaurants", "get_menu", "check_train_schedule", "apply_coupon", "book_order", or null for user/assistant text),
    "tool_args": object or null,
    "content": "<utterance, reasoning, or realistic structured JSON tool response>"
  }
- "final_state": "<confirmed booking/order/plan summary>"

Strict logical rules:
1. Alternate realistically between `user` requests (including at least 1 mid-task clarification or constraint check), `assistant` planning + `tool_name`/`tool_args` calls, and `tool` JSON observations.
2. Check multiple candidates, verify prices/times/inventory/coupons accurately before final confirmation.
3. Output ONLY a valid JSON object with no markdown fences."""


NATIVE_WEBARENA_SYSTEM_PROMPT = """You are a web-agent trajectory simulator reproducing the native schema of WebArena / BrowserGym (Accessibility-Tree Observation -> Thought -> Atomic Browser Action).
Output a single JSON object with keys:
- "task_id": string
- "sites": list of strings (e.g. ["shopping"], ["gitlab"], ["map"], ["reddit"]),
- "intent": string,
- "trajectory": JSON array of 24 to 36 steps. Each step MUST have:
  {
    "step_id": int (0-indexed),
    "parent_step_id": int or null,
    "agent": "WebAgent" | "BrowserEnv",
    "url": "<current page URL>",
    "page_title": "<current tab title>",
    "a11y_tree_snippet": "<compact accessibility tree with element IDs like [104] button 'Search', [218] textbox 'Filter'>",
    "thought": "<agent's reasoning grounded in the visible a11y_tree>",
    "action": "<WebArena atomic action: goto [url] | click [id] | type [id] [text] | press [Enter] | scroll [down/up] | go_back | stop [answer]>"
  }
- "final_answer": string

Strict logical rules:
1. Every `click [id]` or `type [id] [text]` MUST reference an element ID that actually appeared in that step's `a11y_tree_snippet`.
2. URLs and page titles must evolve consistently after each navigation/click/search action; include realistic pagination, filtering, or checking 2-3 detail pages before `stop [answer]`.
3. Output ONLY a valid JSON object with no markdown fences."""


NATIVE_GENERATION_PROMPT_TEMPLATE = """Benchmark Source: {benchmark_upper} (Native Original Schema)
Task Query: {question}
Available Environment Context: {context}
Trajectory Type: {trajectory_mode_desc}

Requirements:
- Generate a complete, logically coherent trajectory with **{min_steps} to {max_steps} steps** in `"trajectory"`.
- Follow the authentic native {benchmark_upper} schema strictly.
- Show realistic intermediate exploration, tool/environment feedback, edge-case checks, and verification.

{fault_instruction}

Output ONLY a single valid JSON object matching the system schema{extra_fault_keys}."""


# ---------------------------------------------------------------------------
# 3. Post-Generation Outcome Verification Prompt (reference answer used ONLY here)
# ---------------------------------------------------------------------------
OUTCOME_VERIFIER_PROMPT = """You are a strict post-generation Outcome Verifier.
Check whether the multi-agent trajectory's final answer satisfies the reference answer / environment success criteria AND whether the reasoning chain is logically consistent without fabricated shortcuts.

Task Query: {question}
Reference Answer / Success Criteria: {reference_answer}
Trajectory Final Output: {final_output}
Trajectory Step Count: {step_count}

Respond ONLY with JSON:
{{"passed": true/false, "logical_score": 1-5, "reason": "<one sentence>"}}"""


BENCHMARK_DESCRIPTIONS: dict[str, str] = {
    "swebench": (
        "SWE-bench: Real-world GitHub software engineering issues in Python repositories "
        "(e.g., Django, scikit-learn, sympy, pytest, requests, matplotlib, astropy). "
        "Agents inspect repo files, reproduce the failing test in a terminal, diagnose root causes, "
        "apply minimal patches, and verify regression & edge-case tests."
    ),
    "vitabench": (
        "VitaBench: Versatile real-world interactive life & business service tasks "
        "(e.g., multi-constraint dining/travel/delivery booking, calendar coordination, "
        "budget-capped itinerary planning, store policy & inventory cross-checking across APIs/tools)."
    ),
    "webarena": (
        "WebArena: Realistic self-hosted web environment tasks across e-commerce (OneStopShop), "
        "GitLab, Reddit/Postmill forums, OpenStreetMap navigation, and CMS admin dashboards. "
        "Agents browse pages, filter tables, inspect orders/issues/routes, and perform verified lookups or actions."
    ),
}


SEED_TASKS: list[BenchmarkSeedTask] = [
    # --- SWE-bench Seeds ---
    BenchmarkSeedTask(
        benchmark="swebench",
        task_id="swebench_django_001",
        task_category="Programming & Debugging",
        question=(
            "Fix Django's `QuerySet.values_list(..., named=True)` when combining `annotate()` with "
            "an expression alias containing a hyphen or reserved keyword, which currently raises "
            "`ValueError: Type names and field names must be valid identifiers` instead of sanitizing "
            "or raising a descriptive FieldError consistent with `namedtuple(rename=True)`."
        ),
        context="Repository: django/django (branch main). Relevant files: django/db/models/query.py, tests/queries/test_qs_combinators.py. Local pytest/runtests.py environment available.",
        reference_answer="Patched NamedValuesListIterable in django/db/models/query.py to handle invalid identifier aliases safely and added unit tests in tests/queries/ passing runtests.py.",
    ),
    BenchmarkSeedTask(
        benchmark="swebench",
        task_id="swebench_sklearn_002",
        task_category="Programming & Debugging",
        question=(
            "In scikit-learn's `ColumnTransformer`, setting `remainder='passthrough'` together with "
            "`verbose_feature_names_out=False` fails with a duplicate feature name ValueError when a "
            "custom transformer returns pandas DataFrames with overlapping column names. Diagnose the "
            "collision detection logic and fix `get_feature_names_out()`."
        ),
        context="Repository: scikit-learn/scikit-learn. Relevant files: sklearn/compose/_column_transformer.py, sklearn/compose/tests/test_column_transformer.py.",
        reference_answer="Fixed collision validation in _check_feature_names_in / get_feature_names_out in sklearn/compose/_column_transformer.py and verified with pytest.",
    ),
    BenchmarkSeedTask(
        benchmark="swebench",
        task_id="swebench_pytest_003",
        task_category="Programming & Debugging",
        question=(
            "Fix pytest's `approx()` comparison when comparing nested dictionaries containing NumPy "
            "scalar floats (`np.float32`) against Python `float` values, where `pytest.approx` currently "
            "raises `TypeError: unsupported operand type(s)` instead of applying relative tolerance."
        ),
        context="Repository: pytest-dev/pytest. Relevant files: src/_pytest/python_api.py, testing/python/approx.py.",
        reference_answer="Updated ApproxMapping and _recursive_sequence_map in src/_pytest/python_api.py to unwrap NumPy scalar types cleanly and passed testing/python/approx.py.",
    ),
    # --- VitaBench Seeds ---
    BenchmarkSeedTask(
        benchmark="vitabench",
        task_id="vitabench_dining_001",
        task_category="Information Retrieval",
        question=(
            "Plan a Friday team dinner for 6 colleagues near Jing'an Temple (Shanghai) starting at 19:00: "
            "total budget <= 1,500 RMB, must offer a private room with no minimum spend above 1,200 RMB, "
            "at least 2 vegetarian main dishes (one colleague is vegetarian), and rating >= 4.5 on Dianping. "
            "Compare candidate restaurants, verify availability, and output the confirmed booking plan."
        ),
        context="Interactive tools available: RestaurantSearchAPI, MenuCatalogAPI, TableReservationAPI, MapDistanceTool.",
        reference_answer="Selected a qualifying restaurant within 1 km of Jing'an Temple, rating >= 4.5, private room available at 19:00 Friday, >=2 vegetarian mains, total estimated bill <= 1,500 RMB.",
    ),
    BenchmarkSeedTask(
        benchmark="vitabench",
        task_id="vitabench_travel_002",
        task_category="Math & Logic Reasoning",
        question=(
            "Book a same-day round-trip high-speed train + airport transfer itinerary from Hangzhou East "
            "to Shanghai Hongqiao for a 10:30-15:30 client meeting at Lujiazui: depart after 07:30, arrive "
            "at Lujiazui >= 20 minutes before 10:30, return train departs after 16:30, total transport cost "
            "<= 260 RMB (second-class seat + metro/taxi)."
        ),
        context="Interactive tools available: RailScheduleAPI, MetroRouteAPI, RideHailingQuoteAPI, CalendarCheckAPI.",
        reference_answer="Confirmed outbound & return G-series trains with Lujiazui metro transfers meeting all time buffers and total cost <= 260 RMB.",
    ),
    BenchmarkSeedTask(
        benchmark="vitabench",
        task_id="vitabench_delivery_003",
        task_category="Data Analysis",
        question=(
            "Order office afternoon tea for 12 people (5 low-sugar oat lattes, 4 iced Americanos, "
            "3 jasmine milk teas without boba) from a single store within 35-minute delivery radius, "
            "applying the optimal platform coupon stack (threshold vouchers vs. delivery fee waiver) "
            "to minimize final checkout price."
        ),
        context="Interactive tools available: DeliveryStoreAPI, CouponWalletAPI, CartPricingCalculator.",
        reference_answer="Identified optimal single-store cart with exact drink customizations and verified maximum-discount coupon combination.",
    ),
    # --- WebArena Seeds ---
    BenchmarkSeedTask(
        benchmark="webarena",
        task_id="webarena_shopping_001",
        task_category="Information Retrieval",
        question=(
            "On the OneStopShop e-commerce portal, find all completed orders placed between October 1 "
            "and December 31 of last year containing 'Wireless Mechanical Keyboard' or 'USB-C Hub', "
            "verify whether any item had a partial refund, and report the net total spent (USD)."
        ),
        context="WebArena environment: OneStopShop (`http://onestopshop.local`), user logged in with Order History & Invoices access.",
        reference_answer="Enumerated all matching Q4 completed orders, subtracted verified partial refunds, and reported exact net USD spend.",
    ),
    BenchmarkSeedTask(
        benchmark="webarena",
        task_id="webarena_gitlab_002",
        task_category="Programming & Debugging",
        question=(
            "In the local WebArena GitLab instance under project `byte-analytics/pipeline`, locate all "
            "open issues labeled `priority::high` assigned to milestone `v2.4` that have no linked merge "
            "request yet, and list their issue IDs and assignees sorted by creation date."
        ),
        context="WebArena environment: GitLab (`http://gitlab.local/byte-analytics/pipeline`), browser and search filters available.",
        reference_answer="Filtered open `priority::high` issues in milestone `v2.4`, verified zero linked MRs per issue page, and returned sorted issue IDs and assignees.",
    ),
    BenchmarkSeedTask(
        benchmark="webarena",
        task_id="webarena_map_003",
        task_category="Math & Logic Reasoning",
        question=(
            "Using OpenStreetMap in WebArena, find the shortest driving distance and estimated travel time "
            "from Carnegie Mellon University (Gates Hillman Center) to Pittsburgh International Airport "
            "via I-376 W, and check if there is a public EV fast-charging station within 1.5 km of the midpoint."
        ),
        context="WebArena environment: OpenStreetMap (`http://osm.local`) with OSRM routing and Nominatim POI search.",
        reference_answer="Reported OSRM driving distance and time along I-376 W and confirmed nearest EV fast-charging POI within 1.5 km of route midpoint.",
    ),
]
