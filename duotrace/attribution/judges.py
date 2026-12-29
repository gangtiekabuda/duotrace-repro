"""Downstream LLM-based Failure Attribution Judges (Section 4.4 & Section 5.1 Table 1).

Supports plug-and-play pairing of full trajectories (Original) or DUOTRACE filtered
evidence (+DUOTRACE) with:
1. `DirectPromptJudge` (Direct prompting with GPT-5, Qwen3.5-plus, DeepSeek-R1, Claude-Sonnet-4)
2. `ECHOJudge` (Hierarchical context + error-pattern attribution, Banerjee et al., 2025)
3. `CORRECTJudge` (Condensed error recognition & premise-vs-consequence verification, Yu et al., 2025)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import time
from typing import Any, Protocol
import httpx

from duotrace.attribution.filter import FilteredEvidence, full_trajectory_as_evidence
from duotrace.data.trajectory import Trajectory


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    """Protocol for any OpenAI-compatible or custom LLM backend."""

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResponse:
        ...


class OpenAICompatibleLLMClient:
    """OpenAI-compatible Chat Completions client supporting GPT-5, Qwen3.5-plus, DeepSeek-R1, etc."""

    def __init__(
        self,
        model: str = "qwen3.5-plus",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "No API key configured for OpenAICompatibleLLMClient. "
                "Set OPENAI_API_KEY (and optional OPENAI_BASE_URL) or use HeuristicDiagnosticLLMClient."
            )
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            text=content,
            prompt_tokens=int(usage.get("prompt_tokens", len(user_prompt.split()))),
            completion_tokens=int(usage.get("completion_tokens", len(content.split()))),
        )


class HeuristicDiagnosticLLMClient:
    """Offline diagnostic judge simulator for local testing without external LLM API keys.

    Inspects step blocks in the prompt for semantic anomalies, malformed tool calls, and
    upstream vs. downstream failure cues, while exhibiting realistic context-length dilution
    when many non-suspect steps obscure middle-of-context anomalies (Liu et al., 2024).
    """

    STEP_PATTERN = re.compile(
        r"\[Step ID:\s*(?P<step>[^|\]]+?)\s*\|\s*Order:\s*(?P<order>\d+)\s*\|"
        r"\s*Agent:\s*(?P<agent>[^|\]]+?)\s*\|\s*Operator:\s*(?P<op>[^|\]]+?)\](?P<tag>[^\n]*)\n"
        r"Content:\s*(?P<content>.*?)(?=\n-{10,}|\Z)",
        re.DOTALL,
    )

    ROOT_CAUSE_CUES = (
        "hallucination",
        "corrupted",
        "deprecated",
        "malformed",
        "0xdeadbeef",
        "non-existent",
        "gibberish",
        "null pointer",
        "schema mismatch",
    )
    DOWNSTREAM_SYMPTOM_CUES = (
        "failed verification",
        "upstream inputs were inconsistent",
        "error",
        "failed",
    )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        matches = list(self.STEP_PATTERN.finditer(user_prompt))
        if not matches:
            reply = json.dumps(
                {"agent": "unknown", "step_id": "v0", "ranked_steps": ["v0"], "reason": "No steps parsed."}
            )
            return LLMResponse(text=reply, prompt_tokens=50, completion_tokens=20)

        num_steps = len(matches)
        is_correct_mode = "premise-vs-consequence" in system_prompt.lower()
        is_echo_mode = "hierarchical error cache" in system_prompt.lower()

        scored: list[tuple[float, str, str]] = []
        for pos, m in enumerate(matches):
            step_id = m.group("step").strip()
            agent = m.group("agent").strip()
            op = m.group("op").strip().lower()
            tag = m.group("tag").strip()
            content = m.group("content").strip().lower()

            score = 0.0
            for cue in self.ROOT_CAUSE_CUES:
                if cue in content or cue in op:
                    score += 2.2
            for cue in self.DOWNSTREAM_SYMPTOM_CUES:
                if cue in content:
                    # Downstream failure summaries often attract naive judges on long contexts
                    score += 1.6 if not is_correct_mode else 0.7

            if "[SUSPECT CANDIDATE]" in tag:
                score += 1.5

            # Simulate "lost-in-the-middle" attenuation on long unfiltered contexts
            if num_steps >= 6:
                rel_pos = pos / max(1, num_steps - 1)
                middle_penalty = 1.8 * (1.0 - abs(2.0 * rel_pos - 1.0))
                if is_echo_mode:
                    middle_penalty *= 0.75
                elif is_correct_mode:
                    middle_penalty *= 0.60
                score -= middle_penalty
                # Recency bias toward terminal failure message in long prompts
                if pos == num_steps - 1:
                    score += 1.2

            scored.append((score, step_id, agent))

        scored.sort(key=lambda item: -item[0])
        best_step = scored[0][1]
        best_agent = scored[0][2]
        ranked_steps = [item[1] for item in scored[:5]]
        reply = json.dumps(
            {
                "agent": best_agent,
                "step_id": best_step,
                "ranked_steps": ranked_steps,
                "reason": f"Identified initiating anomaly at step {best_step} by {best_agent}.",
            }
        )
        p_toks = max(1, int(len(user_prompt.split()) * 1.3))
        c_toks = max(1, int(len(reply.split()) * 1.3))
        return LLMResponse(text=reply, prompt_tokens=p_toks, completion_tokens=c_toks)


@dataclass
class AttributionPrediction:
    """Final attribution result returned by a downstream LLM judge."""

    trajectory_id: str
    predicted_agent: str
    predicted_step_id: str
    ranked_steps: list[str] = field(default_factory=list)
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0


def _parse_judge_json(
    raw_text: str,
    evidence: FilteredEvidence,
) -> tuple[str, str, list[str], str]:
    """Robustly parse JSON output from an LLM judge, falling back to regex matching over evidence."""
    valid_map = {
        (n.orig_node_id or n.node_id): n.agent for n in evidence.retained_nodes
    }
    json_match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            step_id = str(parsed.get("step_id", parsed.get("when", parsed.get("step", "")))).strip()
            agent = str(parsed.get("agent", parsed.get("who", ""))).strip()
            ranked_raw = parsed.get("ranked_steps", [])
            ranked = [str(s).strip() for s in ranked_raw if str(s).strip()]
            reason = str(parsed.get("reason", parsed.get("explanation", "")))
            if step_id in valid_map and not agent:
                agent = valid_map[step_id]
            if step_id not in ranked and step_id:
                ranked.insert(0, step_id)
            if step_id:
                return agent, step_id, ranked, reason
        except json.JSONDecodeError:
            pass

    # Fallback: match first mentioned valid step ID in the response
    for sid, ag in valid_map.items():
        if re.search(rf"\b{re.escape(sid)}\b", raw_text):
            return ag, sid, [sid], raw_text.strip()

    if evidence.candidate_orig_ids:
        top_sid = evidence.candidate_orig_ids[0]
        return valid_map.get(top_sid, "unknown"), top_sid, list(evidence.candidate_orig_ids), raw_text.strip()
    first_node = evidence.retained_nodes[0]
    sid = first_node.orig_node_id or first_node.node_id
    return first_node.agent, sid, [sid], raw_text.strip()


class DirectPromptJudge:
    """Direct LLM prompting failure attribution judge (Table 1: LLM-based Prompting)."""

    SYSTEM_PROMPT = (
        "You are an expert multi-agent system debugger performing Root-Cause Failure Attribution.\n"
        "Given a task query and execution trajectory evidence, identify the INITIATING root-cause "
        "step (When) and its acting agent (Who) responsible for the task failure, distinguishing "
        "the root error from its downstream cascading consequences.\n"
        "Respond strictly in JSON format:\n"
        '{"agent": "<responsible_agent>", "step_id": "<root_cause_step_id>", '
        '"ranked_steps": ["<top1_step_id>", "<top2_step_id>"], "reason": "<brief_diagnosis>"}'
    )

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def attribute(
        self,
        trajectory: Trajectory,
        evidence: FilteredEvidence | None = None,
    ) -> AttributionPrediction:
        ev = evidence or full_trajectory_as_evidence(trajectory)
        include_tags = evidence is not None
        user_prompt = (
            ev.format_for_llm(include_suspect_tags=include_tags)
            + "\n\nIdentify the single initiating root-cause agent and step_id in JSON."
        )
        t0 = time.perf_counter()
        resp = self.client.complete(self.SYSTEM_PROMPT, user_prompt)
        elapsed = time.perf_counter() - t0
        agent, step_id, ranked, reason = _parse_judge_json(resp.text, ev)
        return AttributionPrediction(
            trajectory_id=trajectory.trajectory_id,
            predicted_agent=agent,
            predicted_step_id=step_id,
            ranked_steps=ranked,
            reasoning=reason,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            latency_sec=elapsed,
        )


class ECHOJudge:
    """Hierarchical context & error-cache LLM-as-a-Judge wrapper (inspired by ECHO, Banerjee et al., 2025)."""

    SUMMARY_SYSTEM_PROMPT = (
        "You are the hierarchical context analyzer of ECHO. Summarize parent-child invocation "
        "anomalies and build a concise hierarchical error cache listing each suspicious branch."
    )
    JUDGE_SYSTEM_PROMPT = (
        "You are the final attribution judge of ECHO using a hierarchical error cache.\n"
        "Trace errors upward along parent-child invocation edges to isolate the earliest "
        "originating error step and acting agent.\n"
        "Respond strictly in JSON:\n"
        '{"agent": "<responsible_agent>", "step_id": "<root_cause_step_id>", '
        '"ranked_steps": ["<top1_step_id>", "<top2_step_id>"], "reason": "<diagnosis>"}'
    )

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def attribute(
        self,
        trajectory: Trajectory,
        evidence: FilteredEvidence | None = None,
    ) -> AttributionPrediction:
        ev = evidence or full_trajectory_as_evidence(trajectory)
        include_tags = evidence is not None
        formatted = ev.format_for_llm(include_suspect_tags=include_tags)

        t0 = time.perf_counter()
        cache_resp = self.client.complete(
            self.SUMMARY_SYSTEM_PROMPT,
            f"{formatted}\n\nProduce a concise bullet list of branch anomalies (error cache).",
        )
        final_prompt = (
            f"{formatted}\n\nHierarchical Error Cache:\n{cache_resp.text}\n\n"
            "Output final root-cause attribution JSON."
        )
        judge_resp = self.client.complete(self.JUDGE_SYSTEM_PROMPT, final_prompt)
        elapsed = time.perf_counter() - t0

        agent, step_id, ranked, reason = _parse_judge_json(judge_resp.text, ev)
        return AttributionPrediction(
            trajectory_id=trajectory.trajectory_id,
            predicted_agent=agent,
            predicted_step_id=step_id,
            ranked_steps=ranked,
            reasoning=reason,
            prompt_tokens=cache_resp.prompt_tokens + judge_resp.prompt_tokens,
            completion_tokens=cache_resp.completion_tokens + judge_resp.completion_tokens,
            latency_sec=elapsed,
        )


class CORRECTJudge:
    """Condensed Error Recognition & Premise-vs-Consequence LLM Judge (inspired by CORRECT, Yu et al., 2025)."""

    CONDENSE_SYSTEM_PROMPT = (
        "You are the condensed error recognizer of CORRECT. For each suspect step, contrast its "
        "upstream parent premise against its own execution output to classify whether the step "
        "INTRODUCED a new error or merely INHERITED corrupted upstream context."
    )
    VERIFY_SYSTEM_PROMPT = (
        "You are the premise-vs-consequence causal attribution judge of CORRECT.\n"
        "Select the exact step whose upstream premise was valid (or root) yet whose execution "
        "first introduced the failure that cascaded downstream.\n"
        "Respond strictly in JSON:\n"
        '{"agent": "<responsible_agent>", "step_id": "<root_cause_step_id>", '
        '"ranked_steps": ["<top1_step_id>", "<top2_step_id>"], "reason": "<diagnosis>"}'
    )

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def attribute(
        self,
        trajectory: Trajectory,
        evidence: FilteredEvidence | None = None,
    ) -> AttributionPrediction:
        ev = evidence or full_trajectory_as_evidence(trajectory)
        include_tags = evidence is not None
        formatted = ev.format_for_llm(include_suspect_tags=include_tags)

        t0 = time.perf_counter()
        critique_resp = self.client.complete(
            self.CONDENSE_SYSTEM_PROMPT,
            f"{formatted}\n\nClassify candidate steps into [INTRODUCED_ERROR] vs [CASCADED_SYMPTOM].",
        )
        verify_prompt = (
            f"{formatted}\n\nCondensed Error Analysis:\n{critique_resp.text}\n\n"
            "Return the initiating root-cause agent and step_id in JSON."
        )
        final_resp = self.client.complete(self.VERIFY_SYSTEM_PROMPT, verify_prompt)
        elapsed = time.perf_counter() - t0

        agent, step_id, ranked, reason = _parse_judge_json(final_resp.text, ev)
        return AttributionPrediction(
            trajectory_id=trajectory.trajectory_id,
            predicted_agent=agent,
            predicted_step_id=step_id,
            ranked_steps=ranked,
            reasoning=reason,
            prompt_tokens=critique_resp.prompt_tokens + final_resp.prompt_tokens,
            completion_tokens=critique_resp.completion_tokens + final_resp.completion_tokens,
            latency_sec=elapsed,
        )
