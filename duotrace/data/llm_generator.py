"""LLM-driven Native Benchmark Trajectory Generator using ByteDance Ark Responses API.

Implements DUOTRACE Section 4.1 (Outcome-Verified Replay) over SWE-bench, VitaBench,
and WebArena tasks using their native original schemas and post-generation Outcome Verification,
then exports both native JSON files and unified DUOTRACE tree JSONL files.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import httpx

from duotrace.data.llm_prompts import (
    BENCHMARK_DESCRIPTIONS,
    BenchmarkSeedTask,
    NATIVE_GENERATION_PROMPT_TEMPLATE,
    NATIVE_SWEBENCH_SYSTEM_PROMPT,
    NATIVE_VITABENCH_SYSTEM_PROMPT,
    NATIVE_WEBARENA_SYSTEM_PROMPT,
    OUTCOME_VERIFIER_PROMPT,
    SEED_TASKS,
    TASK_EXPANSION_PROMPT,
)
from duotrace.data.trajectory import StepNode, Trajectory, estimate_tokens, save_trajectories_jsonl


DEFAULT_ARK_URL = "https://ark-cn-beijing.bytedance.net/api/v3/responses"
DEFAULT_ARK_MODEL = "ep-20261022165636-kqsk9"

_NATIVE_SYSTEM_PROMPTS: dict[str, str] = {
    "swebench": NATIVE_SWEBENCH_SYSTEM_PROMPT,
    "vitabench": NATIVE_VITABENCH_SYSTEM_PROMPT,
    "webarena": NATIVE_WEBARENA_SYSTEM_PROMPT,
}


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
            raise RuntimeError("ARK_API_KEY is not set. Export ARK_API_KEY or pass --api-key.")
        self.model = model
        self.endpoint_url = endpoint_url
        self.enable_thinking = enable_thinking
        self.enable_web_search = enable_web_search
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def _extract_output_text(resp_json: dict[str, Any]) -> str:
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
        if self.enable_web_search if use_web_search is None else use_web_search:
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
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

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
) -> list[BenchmarkSeedTask]:
    """Use Ark LLM to expand seed tasks into `target_count` diverse benchmark tasks."""
    seeds = [t for t in SEED_TASKS if t.benchmark == benchmark]
    tasks: list[BenchmarkSeedTask] = list(seeds)
    if len(tasks) >= target_count:
        return tasks[:target_count]

    seed_preview = json.dumps([asdict(s) for s in seeds], indent=2, ensure_ascii=False)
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
                        task_id=f"{benchmark}_gen_{len(tasks) + 1:04d}",
                        task_category=str(item.get("task_category", "Information Retrieval")),
                        question=q,
                        context=str(item.get("context", "")),
                        reference_answer=str(item.get("reference_answer", "")),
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


def generate_native_trajectory(
    client: ArkResponsesClient,
    task: BenchmarkSeedTask,
    is_normal: bool = True,
    min_steps: int = 20,
    max_steps: int = 34,
    verify_outcome: bool = True,
) -> dict[str, Any] | None:
    """Generate a trajectory in the native original schema of SWE-bench, VitaBench, or WebArena."""
    bm = task.benchmark.lower()
    sys_prompt = _NATIVE_SYSTEM_PROMPTS[bm]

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
    normal_count: int = 700,
    failure_count: int = 250,
    min_steps: int = 20,
    max_steps: int = 34,
    workers: int = 8,
    verify_outcome: bool = True,
) -> dict[str, Any]:
    """Generate native SWE-bench / VitaBench / WebArena trajectories and export DUOTRACE JSONL."""
    out_root = Path(output_dir)
    raw_native_root = out_root / "raw_native_benchmark_format"
    jsonl_root = out_root / "duotrace_jsonl"
    benchmarks = ("swebench", "vitabench", "webarena")

    for split in ("Normal", "Failure"):
        for bm in benchmarks:
            (raw_native_root / split / bm).mkdir(parents=True, exist_ok=True)
    jsonl_root.mkdir(parents=True, exist_ok=True)

    total_needed = normal_count + failure_count
    task_pool_file = out_root / "expanded_tasks_pool.json"
    if task_pool_file.exists():
        pool_data = json.loads(task_pool_file.read_text(encoding="utf-8"))
        tasks = [BenchmarkSeedTask(**d) for d in pool_data["tasks"]]
        print(f"Resumed {len(tasks)} tasks from {task_pool_file}.")
    else:
        tasks = []
        for idx, bm in enumerate(benchmarks):
            n_bm = total_needed // 3 + (1 if idx < total_needed % 3 else 0)
            if n_bm > 0:
                print(f"Expanding {n_bm} tasks for {bm.upper()} ...")
                tasks.extend(expand_tasks_for_benchmark(client, bm, n_bm))
        task_pool_file.write_text(
            json.dumps({"tasks": [asdict(t) for t in tasks]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    jobs: list[tuple[bool, int, BenchmarkSeedTask, Path]] = []
    norm_counters = {bm: 0 for bm in benchmarks}
    for t in tasks[:normal_count]:
        norm_counters[t.benchmark] += 1
        c = norm_counters[t.benchmark]
        jobs.append((True, c, t, raw_native_root / "Normal" / t.benchmark / f"{c}.json"))

    fail_counters = {bm: 0 for bm in benchmarks}
    for t in tasks[normal_count : normal_count + failure_count]:
        fail_counters[t.benchmark] += 1
        c = fail_counters[t.benchmark]
        jobs.append((False, c, t, raw_native_root / "Failure" / t.benchmark / f"{c}.json"))

    pending = [j for j in jobs if not j[3].exists()]
    print(f"Total target trajectories: {len(jobs)} | Already done: {len(jobs) - len(pending)} | Pending: {len(pending)}")

    def _run_one(job: tuple[bool, int, BenchmarkSeedTask, Path]) -> tuple[str, bool, int]:
        is_norm, idx, task, dest = job
        for attempt in range(3):
            try:
                rec = generate_native_trajectory(
                    client=client,
                    task=task,
                    is_normal=is_norm,
                    min_steps=min_steps,
                    max_steps=max_steps,
                    verify_outcome=verify_outcome,
                )
                if rec is not None:
                    dest.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                    return (f"{task.benchmark}/{dest.name}", True, len(rec["trajectory"]))
            except Exception as exc:
                if attempt == 2:
                    print(f"[Error] Failed {task.benchmark} {'Normal' if is_norm else 'Failure'} #{idx}: {exc}")
        return (dest.name, False, 0)

    done_ok = 0
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for idx_done, (fname, ok, n_steps) in enumerate(ex.map(_run_one, pending), start=1):
                if ok:
                    done_ok += 1
                if idx_done % 10 == 0 or idx_done == len(pending):
                    print(f"[Progress] {idx_done}/{len(pending)} completed ({done_ok} succeeded, latest={fname} steps={n_steps})")

    def _export_native(split_name: str) -> list[Trajectory]:
        trajs: list[Trajectory] = []
        for bm in benchmarks:
            files = sorted((raw_native_root / split_name / bm).glob("*.json"), key=lambda p: int(p.stem))
            for fp in files:
                rec = json.loads(fp.read_text(encoding="utf-8"))
                trajs.append(parse_native_record_to_trajectory(rec, file_stem=f"{split_name.lower()}_{fp.stem}"))
        return trajs

    nat_norm = _export_native("Normal")
    nat_fail = _export_native("Failure")

    save_trajectories_jsonl(nat_norm, jsonl_root / "normal_train_all.jsonl")
    save_trajectories_jsonl(nat_fail, jsonl_root / "failure_test_all.jsonl")

    manifest = {
        "output_dir": str(out_root),
        "native_normal_count": len(nat_norm),
        "native_failure_count": len(nat_fail),
        "total_trajectories": len(nat_norm) + len(nat_fail),
        "avg_steps": round(sum(t.num_nodes for t in (nat_norm + nat_fail)) / max(1, len(nat_norm) + len(nat_fail)), 2),
    }
    (out_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
