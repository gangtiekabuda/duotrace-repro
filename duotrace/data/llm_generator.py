"""LLM-driven Who&When-style Trajectory Generator using ByteDance Ark Responses API.

Implements DUOTRACE Section 4.1 (Outcome-Verified Replay) over SWE-bench, VitaBench,
and WebArena tasks, generating:
- Hand-Crafted (Magnetic-One) trajectories with >= 50 steps (multi-phase coherent chaining)
- Algorithm-Generated (CaptainAgent) trajectories with >= 20 steps
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid
import httpx

from duotrace.data.llm_prompts import (
    AG_GENERATION_PROMPT_TEMPLATE,
    AG_SYSTEM_PROMPT,
    BENCHMARK_DESCRIPTIONS,
    BenchmarkSeedTask,
    HC_PHASE_PROMPT_TEMPLATE,
    HC_SYSTEM_PROMPT,
    NATIVE_GENERATION_PROMPT_TEMPLATE,
    NATIVE_SWEBENCH_SYSTEM_PROMPT,
    NATIVE_VITABENCH_SYSTEM_PROMPT,
    NATIVE_WEBARENA_SYSTEM_PROMPT,
    OUTCOME_VERIFIER_PROMPT,
    SEED_TASKS,
    TASK_EXPANSION_PROMPT,
    build_hc_phase_goals,
)
from duotrace.data.trajectory import StepNode, Trajectory, estimate_tokens, save_trajectories_jsonl
from duotrace.data.who_and_when import parse_who_and_when_instance


DEFAULT_ARK_URL = "https://ark-cn-beijing.bytedance.net/api/v3/responses"
DEFAULT_ARK_MODEL = "ep-20261022165636-kqsk9"


class ArkResponsesClient:
    """Client for ByteDance Ark `/api/v3/responses` endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_ARK_MODEL,
        endpoint_url: str = DEFAULT_ARK_URL,
        enable_thinking: bool = False,
        enable_web_search: bool = False,
        timeout: float = 180.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key or os.environ.get("ARK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "ARK_API_KEY is not set. Export ARK_API_KEY or pass --api-key."
            )
        self.model = model
        self.endpoint_url = endpoint_url
        self.enable_thinking = enable_thinking
        self.enable_web_search = enable_web_search
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def _extract_output_text(resp_json: dict[str, Any]) -> str:
        """Parse text from Ark Responses API `output` list."""
        if "output_text" in resp_json and isinstance(resp_json["output_text"], str):
            return resp_json["output_text"]
        parts: list[str] = []
        for item in resp_json.get("output", []):
            if item.get("type") == "message":
                for block in item.get("content", []):
                    if block.get("type") in {"output_text", "text"} and "text" in block:
                        parts.append(str(block["text"]))
        if parts:
            return "\n".join(parts).strip()
        # Fallback for OpenAI chat-completions compatibility
        choices = resp_json.get("choices", [])
        if choices:
            return str(choices[0].get("message", {}).get("content", "")).strip()
        return ""

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        use_web_search: bool | None = None,
        temperature: float = 0.7,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "temperature": temperature,
            "thinking": {"type": "enabled" if self.enable_thinking else "disabled"},
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
        }
        if (self.enable_web_search if use_web_search is None else use_web_search):
            payload["tools"] = [{"type": "web_search", "max_keyword": 3}]

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(self.endpoint_url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                text = self._extract_output_text(data)
                if text:
                    return text
                raise ValueError("Empty text returned by Ark Responses API.")
            except Exception as exc:
                last_err = exc
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
        raise RuntimeError(f"Ark API call failed after {self.max_retries} retries: {last_err}")


def extract_json_payload(raw_text: str) -> Any:
    """Robustly parse a JSON object or array from an LLM response."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Locate outermost [...] or {...}
    first_arr = cleaned.find("[")
    first_obj = cleaned.find("{")
    starts = [pos for pos in (first_arr, first_obj) if pos != -1]
    if not starts:
        raise ValueError(f"No JSON structure found in response: {cleaned[:200]!r}")
    start_pos = min(starts)
    open_ch = cleaned[start_pos]
    close_ch = "]" if open_ch == "[" else "}"
    end_pos = cleaned.rfind(close_ch)
    if end_pos <= start_pos:
        raise ValueError(f"Unclosed JSON structure in response: {cleaned[:200]!r}")
    return json.loads(cleaned[start_pos : end_pos + 1])


def expand_tasks_for_benchmark(
    client: ArkResponsesClient,
    benchmark: str,
    target_count: int,
    batch_size: int = 10,
    style: str = "handcraft",
) -> list[BenchmarkSeedTask]:
    """Use Ark LLM to expand seed tasks into `target_count` diverse benchmark tasks."""
    seeds = [t for t in SEED_TASKS if t.benchmark == benchmark]
    tasks: list[BenchmarkSeedTask] = [
        BenchmarkSeedTask(
            benchmark=t.benchmark,
            task_id=t.task_id,
            task_category=t.task_category,
            question=t.question,
            context=t.context,
            reference_answer=t.reference_answer,
            target_style=style,
        )
        for t in seeds
    ]
    if len(tasks) >= target_count:
        return tasks[:target_count]

    seed_preview = json.dumps(
        [
            {
                "task_id": s.task_id,
                "task_category": s.task_category,
                "question": s.question,
                "context": s.context,
                "reference_answer": s.reference_answer,
            }
            for s in seeds
        ],
        indent=2,
        ensure_ascii=False,
    )

    seen_questions = {t.question.strip().lower() for t in tasks}
    batch_idx = 0
    while len(tasks) < target_count:
        need = min(batch_size, target_count - len(tasks))
        prompt = TASK_EXPANSION_PROMPT.format(
            benchmark_upper=benchmark.upper(),
            benchmark=benchmark,
            benchmark_desc=BENCHMARK_DESCRIPTIONS[benchmark],
            seed_examples=seed_preview,
            count=need,
        )
        try:
            raw = client.generate_text(
                system_prompt="You are a precise benchmark task author. Output ONLY valid JSON.",
                user_prompt=prompt,
                temperature=0.85,
            )
            parsed = extract_json_payload(raw)
            if not isinstance(parsed, list):
                continue
            for item in parsed:
                q = str(item.get("question", "")).strip()
                if not q or q.lower() in seen_questions:
                    continue
                seen_questions.add(q.lower())
                tasks.append(
                    BenchmarkSeedTask(
                        benchmark=benchmark,
                        task_id=f"{benchmark}_{style}_{len(tasks) + 1:04d}",
                        task_category=str(item.get("task_category", "Information Retrieval")),
                        question=q,
                        context=str(item.get("context", "")),
                        reference_answer=str(item.get("reference_answer", "")),
                        target_style=style,
                    )
                )
                if len(tasks) >= target_count:
                    break
        except Exception as exc:
            print(f"[Warn] Task expansion batch {batch_idx} for {benchmark} failed: {exc}")
        batch_idx += 1
        if batch_idx > (target_count // max(1, batch_size)) + 15:
            break
    return tasks[:target_count]


def _normalize_hc_steps(steps: list[dict[str, Any]]) -> list[dict[str, str]]:
    valid: list[dict[str, str]] = []
    for item in steps:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "Orchestrator (thought)")).strip()
        content = str(item.get("content", "")).strip()
        if content:
            valid.append({"role": role, "content": content})
    return valid


def _normalize_ag_steps(steps: list[dict[str, Any]]) -> list[dict[str, str]]:
    valid: list[dict[str, str]] = []
    for item in steps:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user")).strip()
        if role not in {"assistant", "user"}:
            role = "user"
        name = str(item.get("name", "DataAnalysis_Expert")).strip()
        content = str(item.get("content", "")).strip()
        if content:
            valid.append({"role": role, "name": name, "content": content})
    return valid


def generate_hc_trajectory(
    client: ArkResponsesClient,
    task: BenchmarkSeedTask,
    is_normal: bool = True,
    min_steps: int = 50,
    verify_outcome: bool = True,
) -> dict[str, Any] | None:
    """Generate a coherent 50+ step Hand-Crafted (Magnetic-One) trajectory across 4 chained phases."""
    phase_goals = build_hc_phase_goals(is_normal=is_normal, total_phases=4)
    mode_desc = (
        "NORMAL SUCCESSFUL EXECUTION (must solve the task accurately and pass all checks)"
        if is_normal
        else "CASCADING FAILURE EXECUTION (inject ONE subtle realistic upstream root-cause error in Phase 2 that cascades downstream)"
    )

    history: list[dict[str, str]] = []
    per_phase_min = max(13, (min_steps + 3) // 4)
    per_phase_max = per_phase_min + 4

    for phase_idx, goal in enumerate(phase_goals, start=1):
        prior_slice = history[-6:] if history else []
        prior_context = (
            "None (this is the start of the trajectory; step 0 MUST be role='human' with the Task Query)."
            if not prior_slice
            else json.dumps(prior_slice, indent=2, ensure_ascii=False)
        )
        fault_instr = ""
        if not is_normal and phase_idx == 2:
            fault_instr = (
                "IMPORTANT FOR THIS FAILURE PHASE: Introduce ONE subtle, realistic root-cause mistake "
                "(e.g., wrong file/page, missed filter criterion, or buggy Python logic) at one worker or "
                "orchestrator step in this phase, and include a concise `\"__is_root_cause__\": true` and "
                "`\"__mistake_reason__\": \"...\"` field ONLY on that exact initiating error step object."
            )

        user_prompt = HC_PHASE_PROMPT_TEMPLATE.format(
            benchmark_upper=task.benchmark.upper(),
            question=task.question,
            context=task.context,
            trajectory_mode_desc=mode_desc,
            phase_idx=phase_idx,
            total_phases=len(phase_goals),
            min_phase_steps=per_phase_min,
            max_phase_steps=per_phase_max,
            phase_goal=goal,
            start_step_idx=len(history),
            prior_context=prior_context,
            fault_instruction=fault_instr,
        )
        raw = client.generate_text(HC_SYSTEM_PROMPT, user_prompt, temperature=0.7)
        parsed = extract_json_payload(raw)
        if isinstance(parsed, dict) and "history" in parsed:
            parsed = parsed["history"]
        if not isinstance(parsed, list):
            return None

        # Capture root-cause metadata if marked on failure step
        for raw_step in parsed:
            if not isinstance(raw_step, dict):
                continue
            if raw_step.get("__is_root_cause__"):
                raw_step["_captured_rc_idx"] = len(history)
            role = str(raw_step.get("role", "Orchestrator (thought)")).strip()
            content = str(raw_step.get("content", "")).strip()
            if content:
                step_entry: dict[str, Any] = {"role": role, "content": content}
                if raw_step.get("__is_root_cause__"):
                    step_entry["_is_rc"] = True
                    step_entry["_rc_reason"] = str(raw_step.get("__mistake_reason__", ""))
                history.append(step_entry)

    # If still slightly below min_steps, insert one coherent verification continuation before termination
    extra_round = 0
    while len(history) < min_steps and extra_round < 2:
        extra_round += 1
        needed = min_steps - len(history) + 2
        # Insert before final termination step if termination already exists
        tail_term = None
        if history and "termination" in history[-1]["role"].lower():
            tail_term = history.pop()

        cont_prompt = HC_PHASE_PROMPT_TEMPLATE.format(
            benchmark_upper=task.benchmark.upper(),
            question=task.question,
            context=task.context,
            trajectory_mode_desc=mode_desc,
            phase_idx=4,
            total_phases=4,
            min_phase_steps=max(4, needed),
            max_phase_steps=max(6, needed + 3),
            phase_goal=(
                "Perform additional fine-grained edge-case auditing and cross-verification cycles "
                "(Ledger -> Delegation -> Next speaker -> Worker) before final termination. "
                "Do NOT emit the termination step yet."
            ),
            start_step_idx=len(history),
            prior_context=json.dumps(
                [{"role": h["role"], "content": h["content"]} for h in history[-5:]],
                indent=2,
                ensure_ascii=False,
            ),
            fault_instruction="",
        )
        raw_extra = client.generate_text(HC_SYSTEM_PROMPT, cont_prompt, temperature=0.7)
        parsed_extra = extract_json_payload(raw_extra)
        if isinstance(parsed_extra, list):
            history.extend(_normalize_hc_steps(parsed_extra))
        if tail_term is not None:
            history.append(tail_term)

    if len(history) < min_steps:
        return None

    # Clean internal markers and extract mistake_step/mistake_agent if failure trajectory
    mistake_step: str | None = None
    mistake_agent: str | None = None
    mistake_reason = ""
    clean_history: list[dict[str, str]] = []

    for idx, step in enumerate(history):
        if step.get("_is_rc") and mistake_step is None:
            mistake_step = str(idx)
            raw_r = step["role"]
            mistake_agent = "Orchestrator" if raw_r.lower().startswith("orchestrator") else raw_r
            mistake_reason = str(step.get("_rc_reason", "Upstream execution anomaly."))
        clean_history.append({"role": step["role"], "content": step["content"]})

    # Ensure step 0 is `human`
    if clean_history[0]["role"].lower() != "human":
        clean_history.insert(0, {"role": "human", "content": f"{task.question}\n"})
        if mistake_step is not None:
            mistake_step = str(int(mistake_step) + 1)

    # Post-generation Outcome Verification (Section 4.1: reference answer used ONLY here!)
    final_output = clean_history[-1]["content"]
    if verify_outcome and is_normal and task.reference_answer:
        ver_prompt = OUTCOME_VERIFIER_PROMPT.format(
            question=task.question,
            reference_answer=task.reference_answer,
            final_output=final_output[-1200:],
            step_count=len(clean_history),
        )
        ver_raw = client.generate_text(
            "You are a strict outcome verifier. Output ONLY JSON.",
            ver_prompt,
            temperature=0.0,
        )
        ver_json = extract_json_payload(ver_raw)
        if not ver_json.get("passed", False):
            return None

    if not is_normal and mistake_step is None:
        # Fallback to first worker step in Phase 2 if model forgot marker
        mid = max(2, len(clean_history) // 3)
        mistake_step = str(mid)
        r_mid = clean_history[mid]["role"]
        mistake_agent = "Orchestrator" if r_mid.lower().startswith("orchestrator") else r_mid
        mistake_reason = "Initiating upstream mistake that propagated to the wrong final answer."

    qid = hashlib.sha256(f"{task.task_id}_{is_normal}_{time.time_ns()}".encode("utf-8")).hexdigest()
    return {
        "history": clean_history,
        "question": task.question,
        "groundtruth": task.reference_answer,
        "is_corrected": is_normal,
        "question_ID": qid,
        "mistake_agent": None if is_normal else mistake_agent,
        "mistake_step": None if is_normal else mistake_step,
        "mistake_reason": "" if is_normal else mistake_reason,
        "benchmark": task.benchmark,
        "task_category": task.task_category,
    }


def generate_ag_trajectory(
    client: ArkResponsesClient,
    task: BenchmarkSeedTask,
    is_normal: bool = True,
    min_steps: int = 20,
    verify_outcome: bool = True,
) -> dict[str, Any] | None:
    """Generate a coherent 20+ step Algorithm-Generated (CaptainAgent) trajectory."""
    mode_desc = (
        "NORMAL SUCCESSFUL EXECUTION (must solve the task accurately and verify all edge cases)"
        if is_normal
        else "CASCADING FAILURE EXECUTION (inject ONE subtle realistic root-cause error by one expert between step 4 and step 14 that cascades to a wrong final answer)"
    )
    fault_instr = ""
    extra_fault_keys = ""
    if not is_normal:
        fault_instr = (
            "IMPORTANT FOR FAILURE MODE: Inject ONE realistic root-cause error (e.g., flawed logic, "
            "code bug, hallucinated assumption, or skipped edge case) between step index 4 and 14. "
            "Downstream experts should build on that flawed output and terminate with the wrong answer. "
            "Report the exact 0-indexed `mistake_step`, `mistake_agent`, and `mistake_reason`."
        )
        extra_fault_keys = (
            ',\n  "mistake_agent": "<ExpertName>",\n'
            '  "mistake_step": "<0-indexed step integer as string>",\n'
            '  "mistake_reason": "<concise explanation of root cause>"'
        )

    user_prompt = AG_GENERATION_PROMPT_TEMPLATE.format(
        benchmark_upper=task.benchmark.upper(),
        question=task.question,
        context=task.context,
        trajectory_mode_desc=mode_desc,
        fault_instruction=fault_instr,
        extra_fault_keys=extra_fault_keys,
    )
    raw = client.generate_text(AG_SYSTEM_PROMPT, user_prompt, temperature=0.7)
    parsed = extract_json_payload(raw)
    if not isinstance(parsed, dict) or "history" not in parsed:
        return None

    sys_prompt = parsed.get("system_prompt", {})
    if not isinstance(sys_prompt, dict) or not sys_prompt:
        sys_prompt = {
            "LeadAnalysis_Expert": "Specialist in problem decomposition and Python scripting.",
            "Verification_Expert": "Specialist in auditing constraints and edge-case testing.",
        }
    history = _normalize_ag_steps(parsed["history"])

    # If model stopped slightly short of min_steps (e.g. 16 steps), run a single continuation expansion
    if len(history) < min_steps:
        tail_term = None
        if history and "TERMINATE" in history[-1]["content"]:
            tail_term = history.pop()
        needed = min_steps - len(history) + 2
        cont_prompt = (
            f"Continue the CaptainAgent group-chat trajectory seamlessly from step {len(history)} "
            f"for {needed} to {needed + 3} MORE steps of realistic verification, edge-case testing, "
            f"and Computer_terminal execution before final consensus.\n"
            f"Task: {task.question}\n"
            f"Last 4 steps:\n{json.dumps(history[-4:], indent=2, ensure_ascii=False)}\n"
            "Output ONLY a valid JSON array of step objects {\"role\": ..., \"name\": ..., \"content\": ...}."
        )
        raw_cont = client.generate_text(AG_SYSTEM_PROMPT, cont_prompt, temperature=0.7)
        extra_steps = extract_json_payload(raw_cont)
        if isinstance(extra_steps, list):
            history.extend(_normalize_ag_steps(extra_steps))
        if tail_term is not None:
            history.append(tail_term)

    if len(history) < min_steps:
        return None

    final_output = str(parsed.get("final_answer", "")) or history[-2]["content"]
    if verify_outcome and is_normal and task.reference_answer:
        ver_prompt = OUTCOME_VERIFIER_PROMPT.format(
            question=task.question,
            reference_answer=task.reference_answer,
            final_output=final_output[-1200:],
            step_count=len(history),
        )
        ver_raw = client.generate_text(
            "You are a strict outcome verifier. Output ONLY JSON.",
            ver_prompt,
            temperature=0.0,
        )
        ver_json = extract_json_payload(ver_raw)
        if not ver_json.get("passed", False):
            return None

    qid = str(uuid.uuid4())
    return {
        "is_correct": is_normal,
        "question": task.question,
        "question_ID": qid,
        "level": "2",
        "ground_truth": task.reference_answer,
        "history": history,
        "mistake_agent": None if is_normal else str(parsed.get("mistake_agent", history[0]["name"])),
        "mistake_step": None if is_normal else str(parsed.get("mistake_step", "4")),
        "mistake_reason": "" if is_normal else str(parsed.get("mistake_reason", "Root-cause logic/code error.")),
        "system_prompt": sys_prompt,
        "benchmark": task.benchmark,
        "task_category": task.task_category,
    }


_NATIVE_SYSTEM_PROMPTS: dict[str, str] = {
    "swebench": NATIVE_SWEBENCH_SYSTEM_PROMPT,
    "vitabench": NATIVE_VITABENCH_SYSTEM_PROMPT,
    "webarena": NATIVE_WEBARENA_SYSTEM_PROMPT,
}


def generate_native_trajectory(
    client: ArkResponsesClient,
    task: BenchmarkSeedTask,
    is_normal: bool = True,
    min_steps: int = 20,
    max_steps: int = 32,
    verify_outcome: bool = True,
) -> dict[str, Any] | None:
    """Generate a trajectory in the native original schema of SWE-bench, VitaBench, or WebArena."""
    bm = task.benchmark.lower()
    sys_prompt = _NATIVE_SYSTEM_PROMPTS.get(bm, NATIVE_SWEBENCH_SYSTEM_PROMPT)
    mode_desc = (
        "NORMAL SUCCESSFUL EXECUTION (accurately completes the task and passes verification)"
        if is_normal
        else "CASCADING FAILURE EXECUTION (inject ONE subtle realistic upstream root-cause mistake between step 3 and step 14 that cascades into a wrong final outcome)"
    )
    fault_instr = ""
    extra_fault_keys = ""
    if not is_normal:
        fault_instr = (
            "IMPORTANT FOR FAILURE MODE: Inject ONE realistic initiating mistake between step 3 and step 14 "
            "(e.g., flawed patch/filter, misclicked element/wrong site, skipped constraint, or wrong tool arg). "
            "Downstream steps should proceed on the corrupted state and conclude with the wrong answer. "
            "Also include top-level keys `mistake_step` (0-indexed int as string), `mistake_agent`, and `mistake_reason`."
        )
        extra_fault_keys = ' plus top-level keys "mistake_agent", "mistake_step", and "mistake_reason"'

    user_prompt = NATIVE_GENERATION_PROMPT_TEMPLATE.format(
        benchmark_upper=bm.upper(),
        question=task.question,
        context=task.context,
        trajectory_mode_desc=mode_desc,
        min_steps=min_steps,
        max_steps=max_steps,
        fault_instruction=fault_instr,
        extra_fault_keys=extra_fault_keys,
    )
    raw = client.generate_text(sys_prompt, user_prompt, temperature=0.7)
    parsed = extract_json_payload(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("trajectory"), list):
        return None

    steps: list[dict[str, Any]] = [s for s in parsed["trajectory"] if isinstance(s, dict)]

    # Continue once if slightly under min_steps
    if len(steps) < min_steps:
        needed = min_steps - len(steps) + 2
        cont_prompt = (
            f"Continue the native {bm.upper()} trajectory seamlessly from step_id {len(steps)} "
            f"for {needed} to {needed + 3} more steps of thorough verification/edge-case checks.\n"
            f"Task: {task.question}\n"
            f"Last 3 steps:\n{json.dumps(steps[-3:], indent=2, ensure_ascii=False)}\n"
            "Output ONLY a valid JSON array of step objects using the exact same native step keys."
        )
        raw_cont = client.generate_text(sys_prompt, cont_prompt, temperature=0.7)
        extra = extract_json_payload(raw_cont)
        if isinstance(extra, list):
            steps.extend([s for s in extra if isinstance(s, dict)])

    if len(steps) < min_steps:
        return None

    # Normalize 0-indexed step_id
    for i, st in enumerate(steps):
        st["step_id"] = i

    final_output = str(
        parsed.get("final_answer")
        or parsed.get("final_state")
        or parsed.get("final_patch_summary")
        or json.dumps(steps[-1], ensure_ascii=False)
    )
    if verify_outcome and is_normal and task.reference_answer:
        ver_prompt = OUTCOME_VERIFIER_PROMPT.format(
            question=task.question,
            reference_answer=task.reference_answer,
            final_output=final_output[-1200:],
            step_count=len(steps),
        )
        ver_raw = client.generate_text(
            "You are a strict outcome verifier. Output ONLY JSON.",
            ver_prompt,
            temperature=0.0,
        )
        ver_json = extract_json_payload(ver_raw)
        if not ver_json.get("passed", False):
            return None

    parsed["trajectory"] = steps
    parsed["benchmark"] = bm
    parsed["schema_style"] = f"native_{bm}"
    parsed["question"] = task.question
    parsed["ground_truth"] = task.reference_answer
    parsed["is_correct"] = is_normal
    parsed["task_category"] = task.task_category
    if is_normal:
        parsed["mistake_agent"] = None
        parsed["mistake_step"] = None
        parsed["mistake_reason"] = ""
    else:
        parsed.setdefault("mistake_step", str(min(5, len(steps) - 1)))
        parsed.setdefault("mistake_agent", str(steps[int(parsed["mistake_step"])].get("agent", "Agent")))
        parsed.setdefault("mistake_reason", "Initiating upstream error that cascaded downstream.")
    return parsed


def parse_native_record_to_trajectory(raw: dict[str, Any], file_stem: str) -> Trajectory:
    """Convert a native SWE-bench / VitaBench / WebArena JSON record into a DUOTRACE `Trajectory`."""
    bm = str(raw.get("benchmark", "swebench")).lower()
    steps = raw.get("trajectory", [])
    nodes: list[StepNode] = []
    edges: list[tuple[str, str]] = []

    for idx, st in enumerate(steps):
        agent = str(st.get("agent") or st.get("role") or f"{bm}_agent")
        if bm == "swebench":
            op = str(st.get("action_type", "bash"))
            content = (
                f"Thought: {st.get('thought', '')}\n"
                f"Action: {st.get('action', '')}\n"
                f"Observation: {st.get('observation', '')}"
            ).strip()
        elif bm == "vitabench":
            op = str(st.get("tool_name") or st.get("role") or "respond")
            args_str = json.dumps(st["tool_args"], ensure_ascii=False) if st.get("tool_args") else ""
            content = f"{st.get('content', '')}\nArgs: {args_str}".strip() if args_str else str(st.get("content", ""))
        else:  # webarena
            act = str(st.get("action", "observe"))
            op = act.split()[0] if act.split() else "browser_action"
            content = (
                f"URL: {st.get('url', '')} | Title: {st.get('page_title', '')}\n"
                f"A11y: {st.get('a11y_tree_snippet', '')}\n"
                f"Thought: {st.get('thought', '')}\n"
                f"Action: {act}"
            ).strip()

        nodes.append(
            StepNode(
                node_id=str(idx),
                agent=agent,
                operator=op,
                content=content,
                token_count=estimate_tokens(content),
                exec_order=idx,
                orig_node_id=str(idx),
            )
        )
        if idx > 0:
            pid = st.get("parent_step_id")
            if isinstance(pid, int) and 0 <= pid < idx:
                edges.append((str(pid), str(idx)))
            else:
                edges.append((str(idx - 1), str(idx)))

    is_norm = bool(raw.get("is_correct", True))
    return Trajectory(
        trajectory_id=f"native_{bm}_{file_stem}",
        query=str(raw.get("question") or raw.get("intent") or raw.get("problem_statement") or ""),
        nodes=nodes,
        edges=edges,
        is_success=is_norm,
        failure_step_id=None if is_norm else str(raw.get("mistake_step")),
        failure_agent=None if is_norm else str(raw.get("mistake_agent")),
        subset=f"native_{bm}",
        task_category=str(raw.get("task_category", bm)),
        metadata={"benchmark": bm, "schema_style": f"native_{bm}"},
    ).ensure_tree()


def run_batch_llm_generation(
    client: ArkResponsesClient,
    output_dir: str | Path,
    hc_normal_count: int = 150,
    ag_normal_count: int = 200,
    hc_failure_count: int = 50,
    ag_failure_count: int = 75,
    native_normal_count: int = 350,
    native_failure_count: int = 125,
    min_hc_steps: int = 50,
    min_ag_steps: int = 20,
    min_native_steps: int = 20,
    workers: int = 8,
    verify_outcome: bool = True,
) -> dict[str, Any]:
    """Generate a hybrid dataset (default 950 trajectories = 50% Who&When style + 50% Native
    SWE-bench / VitaBench / WebArena styles) with incremental checkpointing and resume.
    """
    out_root = Path(output_dir)
    raw_waw_root = out_root / "raw_who_and_when_format"
    raw_native_root = out_root / "raw_native_benchmark_format"
    jsonl_root = out_root / "duotrace_jsonl"

    for split in ("Normal", "Failure"):
        for sub in ("Hand-Crafted", "Algorithm-Generated"):
            (raw_waw_root / split / sub).mkdir(parents=True, exist_ok=True)
        for bm in ("swebench", "vitabench", "webarena"):
            (raw_native_root / split / bm).mkdir(parents=True, exist_ok=True)
    jsonl_root.mkdir(parents=True, exist_ok=True)

    benchmarks = ("swebench", "vitabench", "webarena")
    total_hc = hc_normal_count + hc_failure_count
    total_ag = ag_normal_count + ag_failure_count
    total_native = native_normal_count + native_failure_count

    # 1. Load or expand task pool across SWE-bench, VitaBench, WebArena
    task_pool_file = out_root / "expanded_tasks_pool.json"
    if task_pool_file.exists():
        pool_data = json.loads(task_pool_file.read_text(encoding="utf-8"))
        hc_tasks = [BenchmarkSeedTask(**d) for d in pool_data.get("hc_tasks", [])]
        ag_tasks = [BenchmarkSeedTask(**d) for d in pool_data.get("ag_tasks", [])]
        native_tasks = [BenchmarkSeedTask(**d) for d in pool_data.get("native_tasks", [])]
        print(
            f"Resumed task pool from {task_pool_file} "
            f"(HC={len(hc_tasks)}, AG={len(ag_tasks)}, Native={len(native_tasks)})."
        )
    else:
        hc_tasks, ag_tasks, native_tasks = [], [], []
        for idx, bm in enumerate(benchmarks):
            n_hc_bm = total_hc // 3 + (1 if idx < total_hc % 3 else 0)
            n_ag_bm = total_ag // 3 + (1 if idx < total_ag % 3 else 0)
            n_nat_bm = total_native // 3 + (1 if idx < total_native % 3 else 0)
            if n_hc_bm > 0:
                print(f"Expanding {n_hc_bm} Who&When-HC tasks for {bm.upper()} ...")
                hc_tasks.extend(expand_tasks_for_benchmark(client, bm, n_hc_bm, style="handcraft"))
            if n_ag_bm > 0:
                print(f"Expanding {n_ag_bm} Who&When-AG tasks for {bm.upper()} ...")
                ag_tasks.extend(expand_tasks_for_benchmark(client, bm, n_ag_bm, style="automated"))
            if n_nat_bm > 0:
                print(f"Expanding {n_nat_bm} Native-{bm.upper()} tasks ...")
                native_tasks.extend(expand_tasks_for_benchmark(client, bm, n_nat_bm, style=f"native_{bm}"))
        task_pool_file.write_text(
            json.dumps(
                {
                    "hc_tasks": [asdict(t) for t in hc_tasks],
                    "ag_tasks": [asdict(t) for t in ag_tasks],
                    "native_tasks": [asdict(t) for t in native_tasks],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # 2. Build hybrid job list with resume check
    # Tuple: (style_key, is_normal, idx, task, dest_path)
    jobs: list[tuple[str, bool, int, BenchmarkSeedTask, Path]] = []
    for i, t in enumerate(hc_tasks[:hc_normal_count]):
        jobs.append(("handcraft", True, i + 1, t, raw_waw_root / "Normal" / "Hand-Crafted" / f"{i + 1}.json"))
    for i, t in enumerate(hc_tasks[hc_normal_count : hc_normal_count + hc_failure_count]):
        jobs.append(("handcraft", False, i + 1, t, raw_waw_root / "Failure" / "Hand-Crafted" / f"{i + 1}.json"))
    for i, t in enumerate(ag_tasks[:ag_normal_count]):
        jobs.append(("automated", True, i + 1, t, raw_waw_root / "Normal" / "Algorithm-Generated" / f"{i + 1}.json"))
    for i, t in enumerate(ag_tasks[ag_normal_count : ag_normal_count + ag_failure_count]):
        jobs.append(("automated", False, i + 1, t, raw_waw_root / "Failure" / "Algorithm-Generated" / f"{i + 1}.json"))

    nat_norm_counters = {bm: 0 for bm in benchmarks}
    for t in native_tasks[:native_normal_count]:
        nat_norm_counters[t.benchmark] += 1
        c = nat_norm_counters[t.benchmark]
        jobs.append(("native", True, c, t, raw_native_root / "Normal" / t.benchmark / f"{c}.json"))

    nat_fail_counters = {bm: 0 for bm in benchmarks}
    for t in native_tasks[native_normal_count : native_normal_count + native_failure_count]:
        nat_fail_counters[t.benchmark] += 1
        c = nat_fail_counters[t.benchmark]
        jobs.append(("native", False, c, t, raw_native_root / "Failure" / t.benchmark / f"{c}.json"))

    pending = [j for j in jobs if not j[4].exists()]
    print(f"Total target trajectories: {len(jobs)} | Already done: {len(jobs) - len(pending)} | Pending: {len(pending)}")

    def _run_one(job: tuple[str, bool, int, BenchmarkSeedTask, Path]) -> tuple[str, bool, int]:
        style, is_norm, idx, task, dest = job
        for attempt in range(3):
            try:
                if style == "handcraft":
                    rec = generate_hc_trajectory(
                        client, task, is_normal=is_norm, min_steps=min_hc_steps, verify_outcome=verify_outcome
                    )
                    n_st = len(rec["history"]) if rec else 0
                elif style == "automated":
                    rec = generate_ag_trajectory(
                        client, task, is_normal=is_norm, min_steps=min_ag_steps, verify_outcome=verify_outcome
                    )
                    n_st = len(rec["history"]) if rec else 0
                else:
                    rec = generate_native_trajectory(
                        client,
                        task,
                        is_normal=is_norm,
                        min_steps=min_native_steps,
                        max_steps=min_native_steps + 14,
                        verify_outcome=verify_outcome,
                    )
                    n_st = len(rec["trajectory"]) if rec else 0
                if rec is not None:
                    dest.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                    return (f"{style}/{dest.parent.name}/{dest.name}", True, n_st)
            except Exception as exc:
                if attempt == 2:
                    print(f"[Error] Failed {style} ({task.benchmark}) {'Normal' if is_norm else 'Failure'} #{idx}: {exc}")
        return (dest.name, False, 0)

    done_ok = 0
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for idx_done, (fname, ok, n_steps) in enumerate(ex.map(_run_one, pending), start=1):
                if ok:
                    done_ok += 1
                if idx_done % 10 == 0 or idx_done == len(pending):
                    print(f"[Progress] {idx_done}/{len(pending)} completed ({done_ok} succeeded, latest={fname} steps={n_steps})")

    # 3. Export all Who&When + Native trajectories into unified DUOTRACE Tree JSONL splits
    def _export_waw(split_name: str, subset_dir: str, subset_key: str, is_norm: bool) -> list[Trajectory]:
        trajs: list[Trajectory] = []
        files = sorted((raw_waw_root / split_name / subset_dir).glob("*.json"), key=lambda p: int(p.stem))
        for fp in files:
            rec = json.loads(fp.read_text(encoding="utf-8"))
            tmp = dict(rec)
            if is_norm:
                tmp["mistake_step"] = "0"
                tmp["mistake_agent"] = ""
            tr = parse_who_and_when_instance(
                tmp, subset=subset_key, file_stem=f"{split_name.lower()}_{fp.stem}", condense_text=False
            )
            if is_norm:
                tr.is_success = True
                tr.failure_step_id = None
                tr.failure_agent = None
            else:
                tr.is_success = False
            trajs.append(tr)
        return trajs

    def _export_native(split_name: str) -> list[Trajectory]:
        trajs: list[Trajectory] = []
        for bm in benchmarks:
            files = sorted((raw_native_root / split_name / bm).glob("*.json"), key=lambda p: int(p.stem))
            for fp in files:
                rec = json.loads(fp.read_text(encoding="utf-8"))
                trajs.append(parse_native_record_to_trajectory(rec, file_stem=f"{split_name.lower()}_{fp.stem}"))
        return trajs

    hc_norm = _export_waw("Normal", "Hand-Crafted", "handcraft", True)
    ag_norm = _export_waw("Normal", "Algorithm-Generated", "automated", True)
    nat_norm = _export_native("Normal")

    hc_fail = _export_waw("Failure", "Hand-Crafted", "handcraft", False)
    ag_fail = _export_waw("Failure", "Algorithm-Generated", "automated", False)
    nat_fail = _export_native("Failure")

    save_trajectories_jsonl(hc_norm, jsonl_root / "normal_train_who_and_when_hc.jsonl")
    save_trajectories_jsonl(ag_norm, jsonl_root / "normal_train_who_and_when_ag.jsonl")
    save_trajectories_jsonl(nat_norm, jsonl_root / "normal_train_native_benchmarks.jsonl")
    save_trajectories_jsonl(hc_norm + ag_norm + nat_norm, jsonl_root / "normal_train_all.jsonl")

    save_trajectories_jsonl(hc_fail, jsonl_root / "failure_test_who_and_when_hc.jsonl")
    save_trajectories_jsonl(ag_fail, jsonl_root / "failure_test_who_and_when_ag.jsonl")
    save_trajectories_jsonl(nat_fail, jsonl_root / "failure_test_native_benchmarks.jsonl")
    save_trajectories_jsonl(hc_fail + ag_fail + nat_fail, jsonl_root / "failure_test_all.jsonl")

    manifest = {
        "output_dir": str(out_root),
        "who_and_when_style": {
            "hc_normal": len(hc_norm),
            "hc_failure": len(hc_fail),
            "ag_normal": len(ag_norm),
            "ag_failure": len(ag_fail),
            "hc_avg_steps": round(sum(t.num_nodes for t in (hc_norm + hc_fail)) / max(1, len(hc_norm) + len(hc_fail)), 2),
            "ag_avg_steps": round(sum(t.num_nodes for t in (ag_norm + ag_fail)) / max(1, len(ag_norm) + len(ag_fail)), 2),
        },
        "native_benchmark_style": {
            "native_normal": len(nat_norm),
            "native_failure": len(nat_fail),
            "native_avg_steps": round(sum(t.num_nodes for t in (nat_norm + nat_fail)) / max(1, len(nat_norm) + len(nat_fail)), 2),
        },
        "total_trajectories": len(hc_norm) + len(ag_norm) + len(nat_norm) + len(hc_fail) + len(ag_fail) + len(nat_fail),
    }
    (out_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
