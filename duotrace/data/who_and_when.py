"""Official Who&When Benchmark Loader, Hierarchical Invocation Tree Builder,
and Pre-Mistake Normal Prefix Truncator.

Supports all 184 instances of Who&When (Zhang et al., 2025b):
- `Hand-Crafted` (58 instances, Magnetic-One logs)
- `Algorithm-Generated` / `Automated` (126 instances, CaptainAgent logs)

Normal training trajectory extraction protocol:
Given an annotated failure trajectory with 0-indexed `mistake_step` m:
- If m > 0, truncate `history[:m]` (strictly before `mistake_step`) and retain all
  induced invocation edges {(u, v) in E | 0 <= u < v < m}.
- Because all constructed invocation edges satisfy 0 <= u < v, every truncated prefix
  (m >= 1) is guaranteed to be a connected, single-rooted directed invocation tree.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from duotrace.data.trajectory import StepNode, Trajectory, estimate_tokens


_DELEGATION_RE = re.compile(r"^Orchestrator\s*\(->\s*([^)]+)\)", re.IGNORECASE)
_ORCH_PAREN_RE = re.compile(r"^Orchestrator\s*\(([^)]+)\)", re.IGNORECASE)


def condense_step_text(text: str, head_chars: int = 900, tail_chars: int = 700) -> str:
    """Condense very long step logs using head + tail windowing for 512-token encoders.

    Preserves both the step's opening intent/action and its concluding output/traceback,
    while raw token consumption `token_count` is still measured on the full uncondensed text.
    """
    cleaned = (text or "").strip()
    limit = head_chars + tail_chars + 40
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:head_chars]}\n...[truncated middle]...\n{cleaned[-tail_chars:]}"


def canonicalize_agent_name(raw_role: str | None, raw_name: str | None, subset: str) -> str:
    """Normalize agent identifier to match Who&When `mistake_agent` annotations."""
    if subset == "handcraft":
        role = (raw_role or "").strip()
        if not role:
            return "unknown_agent"
        if role.lower().startswith("orchestrator"):
            return "Orchestrator"
        return role
    # Algorithm-Generated (CaptainAgent) stores speaker identity in `name`
    name = (raw_name or raw_role or "unknown_agent").strip()
    return name


def infer_operator_name(
    raw_role: str | None,
    raw_name: str | None,
    content: str,
    subset: str,
    step_idx: int,
) -> str:
    """Infer functional operator / tool action o_i in O from Who&When step fields."""
    text = (content or "").strip()
    low = text.lower()

    if subset == "handcraft":
        role = (raw_role or "").strip()
        if role.lower() == "human":
            return "user_query"
        m_del = _DELEGATION_RE.match(role)
        if m_del:
            target = m_del.group(1).strip()
            return f"delegate_to_{target}"
        m_orch = _ORCH_PAREN_RE.match(role)
        if m_orch:
            sub_action = m_orch.group(1).strip().lower()
            if "termination" in sub_action:
                return "terminate_task"
            if text.startswith("Initial plan:"):
                return "formulate_initial_plan"
            if text.startswith("Updated Ledger:"):
                return "update_task_ledger"
            if text.startswith("Next speaker"):
                return "select_next_speaker"
            if "final answer" in low[:80]:
                return "synthesize_final_answer"
            return "orchestrator_thought"

        role_low = role.lower()
        if "websurfer" in role_low:
            if low.startswith("i clicked") or "clicked '" in low[:80]:
                return "browser_click"
            if low.startswith("i typed") or "typed '" in low[:80]:
                return "browser_type_query"
            if "visited" in low[:80] or "navigated" in low[:80]:
                return "browser_navigate"
            if "scrolled" in low[:80]:
                return "browser_scroll"
            return "web_browse"
        if "computerterminal" in role_low:
            return "execute_terminal_code"
        if "filesurfer" in role_low:
            return "inspect_local_file"
        if "assistant" in role_low:
            if "```python" in low:
                return "write_python_script"
            if "```sh" in low or "```bash" in low:
                return "write_shell_command"
            return "assistant_reasoning"
        return "agent_step"

    # Algorithm-Generated (CaptainAgent)
    speaker = (raw_name or raw_role or "").strip()
    if "terminal" in speaker.lower():
        return "execute_code_sandbox"
    if step_idx == 0 and "# general task" in low:
        if "```python" in low:
            return "initial_plan_and_code"
        return "initial_task_plan"
    if "```python" in low:
        return "generate_python_code"
    if "```sh" in low or "```bash" in low:
        return "generate_shell_code"
    if "terminate" in text:
        return "submit_final_answer"
    if "verif" in speaker.lower() or "valid" in speaker.lower():
        return "verify_intermediate_result"
    return "specialist_reasoning"


def build_invocation_edges(history: list[dict[str, Any]], subset: str) -> list[tuple[str, str]]:
    """Construct hierarchical parent-child invocation edges (u, v) with 0 <= u < v < N.

    - Hand-Crafted (Magnetic-One):
      v0 (`human`) -> v1 (`Initial plan`) -> ledger thought cycles (`Updated Ledger`),
      where each ledger cycle invokes `Next speaker` / `Orchestrator (-> Worker)` which
      in turn directly invokes the delegated `Worker` step (`WebSurfer`, `Assistant`,
      `ComputerTerminal`, `FileSurfer`).
    - Algorithm-Generated (CaptainAgent):
      v0 is the root coordinator/lead step; `Computer_terminal` executions attach as direct
      children of the immediately preceding code-authoring Expert step; subsequent Expert
      steps attach to the prior Expert step if continuing the same agent's loop, or to root
      v0 when a new specialist Expert is dispatched by the group chat manager.
    """
    n = len(history)
    if n <= 1:
        return []

    edges: list[tuple[str, str]] = []

    if subset == "handcraft":
        plan_root = 0
        current_ledger = 0
        current_delegation = -1

        for i in range(1, n):
            role = str(history[i].get("role") or "").strip()
            text = str(history[i].get("content") or "").strip()

            if i == 1 and role.lower().startswith("orchestrator"):
                edges.append((str(0), str(1)))
                plan_root = 1
                current_ledger = 1
                continue

            if _DELEGATION_RE.match(role):
                parent = current_ledger if current_ledger >= 0 else plan_root
                edges.append((str(parent), str(i)))
                current_delegation = i
            elif role.lower().startswith("orchestrator"):
                if text.startswith("Updated Ledger:") or "termination" in role.lower():
                    # Start of a new ledger evaluation cycle under the plan spine
                    parent = plan_root
                    edges.append((str(parent), str(i)))
                    current_ledger = i
                    current_delegation = -1
                else:
                    # e.g., 'Next speaker ...' or follow-up thought within current cycle
                    parent = current_ledger if current_ledger >= 0 else plan_root
                    edges.append((str(parent), str(i)))
                    current_ledger = i
            else:
                # Worker execution (WebSurfer / Assistant / ComputerTerminal / FileSurfer)
                if current_delegation > 0:
                    parent = current_delegation
                elif current_ledger >= 0:
                    parent = current_ledger
                else:
                    parent = i - 1
                edges.append((str(parent), str(i)))
        return edges

    # Algorithm-Generated (CaptainAgent)
    last_expert_idx = 0
    last_speaker_by_agent: dict[str, int] = {}
    first_ag = canonicalize_agent_name(history[0].get("role"), history[0].get("name"), subset)
    last_speaker_by_agent[first_ag] = 0

    for i in range(1, n):
        ag = canonicalize_agent_name(history[i].get("role"), history[i].get("name"), subset)
        content = str(history[i].get("content") or "")

        if "terminal" in ag.lower():
            # Sandbox execution is directly invoked by the preceding expert step
            parent = last_expert_idx if last_expert_idx < i else i - 1
            edges.append((str(parent), str(i)))
        else:
            prev_ag = canonicalize_agent_name(
                history[i - 1].get("role"), history[i - 1].get("name"), subset
            )
            if ag in last_speaker_by_agent:
                # Continuing iterative refinement of the same expert (e.g. after terminal feedback)
                if "terminal" in prev_ag.lower():
                    parent = i - 1
                else:
                    parent = last_speaker_by_agent[ag]
            else:
                # Newly dispatched specialist expert in group chat: attach to previous expert/terminal
                # if building on concrete output, or root 0 if terminal reported "no code to execute"
                prev_text = str(history[i - 1].get("content") or "").lower()
                if "there is no code" in prev_text:
                    parent = 0
                else:
                    parent = i - 1
            edges.append((str(parent), str(i)))
            last_expert_idx = i
            last_speaker_by_agent[ag] = i

    return edges


def parse_who_and_when_instance(
    data: dict[str, Any],
    subset: str,
    file_stem: str,
    condense_text: bool = True,
) -> Trajectory:
    """Parse a single Who&When JSON object into a DUOTRACE `Trajectory`."""
    history: list[dict[str, Any]] = data["history"]
    query = str(data.get("question", "")).strip()
    q_id = str(data.get("question_ID", file_stem))
    traj_id = f"{subset}_{file_stem}"

    mistake_step = int(data["mistake_step"])
    raw_mistake_agent = str(data["mistake_agent"]).strip()
    # Normalize mistake_agent in case an annotation contains parenthetical suffix
    if subset == "handcraft" and raw_mistake_agent.lower().startswith("orchestrator"):
        mistake_agent = "Orchestrator"
    else:
        mistake_agent = raw_mistake_agent

    nodes: list[StepNode] = []
    for idx, entry in enumerate(history):
        raw_role = entry.get("role")
        raw_name = entry.get("name")
        raw_content = str(entry.get("content") or "")

        agent = canonicalize_agent_name(raw_role, raw_name, subset)
        operator = infer_operator_name(raw_role, raw_name, raw_content, subset, idx)
        full_token_est = estimate_tokens(raw_content)
        content_for_model = condense_step_text(raw_content) if condense_text else raw_content

        nodes.append(
            StepNode(
                node_id=str(idx),
                agent=agent,
                operator=operator,
                content=content_for_model,
                token_count=full_token_est,
                exec_order=idx,
                orig_node_id=str(idx),
                metadata={
                    "raw_role": raw_role,
                    "raw_name": raw_name,
                    "is_human_prompt": (subset == "handcraft" and str(raw_role).strip().lower() == "human"),
                },
            )
        )

    edges = build_invocation_edges(history, subset=subset)
    traj = Trajectory(
        trajectory_id=traj_id,
        query=query,
        nodes=nodes,
        edges=edges,
        is_success=False,
        failure_step_id=str(mistake_step),
        failure_agent=mistake_agent,
        subset=subset,
        task_category=str(data.get("level", "who_and_when")),
        metadata={
            "question_id": q_id,
            "file_name": f"{file_stem}.json",
            "mistake_reason": str(data.get("mistake_reason", "")),
        },
    )
    return traj.ensure_tree()


def load_who_and_when_dataset(
    data_dir: str | Path,
    condense_text: bool = True,
) -> dict[str, list[Trajectory]]:
    """Load all 58 Hand-Crafted and 126 Algorithm-Generated trajectories from `data_dir`."""
    root = Path(data_dir)
    hc_files = sorted((root / "Hand-Crafted").glob("*.json"), key=lambda p: int(p.stem))
    ag_files = sorted((root / "Algorithm-Generated").glob("*.json"), key=lambda p: int(p.stem))

    handcraft = [
        parse_who_and_when_instance(
            json.loads(fp.read_text(encoding="utf-8")),
            subset="handcraft",
            file_stem=fp.stem,
            condense_text=condense_text,
        )
        for fp in hc_files
    ]
    automated = [
        parse_who_and_when_instance(
            json.loads(fp.read_text(encoding="utf-8")),
            subset="automated",
            file_stem=fp.stem,
            condense_text=condense_text,
        )
        for fp in ag_files
    ]
    return {
        "handcraft": handcraft,
        "automated": automated,
        "all": handcraft + automated,
    }


def extract_pre_mistake_normal_prefixes(
    trajectories: list[Trajectory],
    min_prefix_nodes: int = 1,
) -> list[Trajectory]:
    """Truncate each trajectory strictly BEFORE `mistake_step` (`steps < mistake_step`).

    Returns normal execution trajectories containing only the error-free prefix steps
    [0, 1, ..., mistake_step - 1] and their induced invocation tree edges.
    """
    normal_prefixes: list[Trajectory] = []
    for traj in trajectories:
        if traj.failure_step_id is None:
            continue
        m_step = int(traj.failure_step_id)
        if m_step < min_prefix_nodes:
            continue
        # Keep only nodes with original step index < mistake_step
        kept_nodes: list[StepNode] = []
        for node in traj.nodes:
            step_idx = int(node.orig_node_id or node.node_id)
            if step_idx < m_step:
                kept_nodes.append(
                    StepNode(
                        node_id=node.node_id,
                        agent=node.agent,
                        operator=node.operator,
                        content=node.content,
                        token_count=node.token_count,
                        exec_order=node.exec_order,
                        orig_node_id=node.orig_node_id,
                        metadata=dict(node.metadata),
                    )
                )
        if len(kept_nodes) < min_prefix_nodes:
            continue

        kept_ids = {n.node_id for n in kept_nodes}
        kept_edges = [(u, v) for u, v in traj.edges if u in kept_ids and v in kept_ids]

        prefix_traj = Trajectory(
            trajectory_id=f"{traj.trajectory_id}__normal_prefix_{m_step}",
            query=traj.query,
            nodes=kept_nodes,
            edges=kept_edges,
            is_success=True,
            failure_step_id=None,
            failure_agent=None,
            subset=traj.subset,
            task_category=traj.task_category,
            is_replay=False,
            metadata={
                **traj.metadata,
                "source_trajectory_id": traj.trajectory_id,
                "truncated_before_step": m_step,
            },
        ).ensure_tree()
        normal_prefixes.append(prefix_traj)

    return normal_prefixes
