"""Download the official Who&When benchmark (58 Hand-Crafted + 126 Algorithm-Generated = 184 instances)
from HuggingFace (`Kevin355/Who_and_When`).
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import urllib.parse
import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "who_and_when"
HF_REPO = "Kevin355/Who_and_When"


def download_who_and_when(out_dir: Path = DEFAULT_OUT_DIR, max_workers: int = 16) -> Path:
    (out_dir / "Hand-Crafted").mkdir(parents=True, exist_ok=True)
    (out_dir / "Algorithm-Generated").mkdir(parents=True, exist_ok=True)

    meta_url = f"https://huggingface.co/api/datasets/{HF_REPO}"
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        resp = client.get(meta_url)
        resp.raise_for_status()
        meta = resp.json()

    json_files = [
        s["rfilename"]
        for s in meta.get("siblings", [])
        if s["rfilename"].startswith("Who&When/") and s["rfilename"].endswith(".json")
    ]
    print(f"Found {len(json_files)} Who&When JSON files on HuggingFace ({HF_REPO}).")

    def _fetch_one(rfile: str) -> str:
        rel = rfile.split("Who&When/", 1)[1]
        dest = out_dir / rel
        if dest.exists() and dest.stat().st_size > 10:
            return rel
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in rfile.split("/"))
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{encoded_path}"
        with httpx.Client(follow_redirects=True, timeout=30.0) as dl_client:
            r = dl_client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
        return rel

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        completed = list(executor.map(_fetch_one, json_files))

    hc_count = len(list((out_dir / "Hand-Crafted").glob("*.json")))
    ag_count = len(list((out_dir / "Algorithm-Generated").glob("*.json")))
    print(
        f"Downloaded {len(completed)} files -> Hand-Crafted: {hc_count}, "
        f"Algorithm-Generated: {ag_count} (Total: {hc_count + ag_count})"
    )
    return out_dir


def inspect_schema(out_dir: Path = DEFAULT_OUT_DIR) -> None:
    for subset in ("Hand-Crafted", "Algorithm-Generated"):
        files = sorted((out_dir / subset).glob("*.json"), key=lambda p: int(p.stem))
        print(f"\n=== {subset}: {len(files)} instances ===")
        step_matches_0idx = 0
        step_matches_1idx = 0
        ms_zero_count = 0
        lengths = []
        ms_values = []
        all_entry_keys: set[str] = set()
        sample_agents: set[str] = set()

        for fp in files:
            data = json.loads(fp.read_text(encoding="utf-8"))
            hist = data["history"]
            lengths.append(len(hist))
            ms = int(data["mistake_step"])
            ms_values.append(ms)
            if ms == 0:
                ms_zero_count += 1
            m_agent = str(data["mistake_agent"]).strip()
            for entry in hist:
                all_entry_keys.update(entry.keys())
                ag = entry.get("name") or entry.get("role") or ""
                if len(sample_agents) < 12 and ag:
                    sample_agents.add(str(ag))

            if 0 <= ms < len(hist):
                ag0 = str(hist[ms].get("name") or hist[ms].get("role") or "").strip()
                if ag0.lower() == m_agent.lower() or m_agent.lower() in ag0.lower() or ag0.lower() in m_agent.lower():
                    step_matches_0idx += 1
            if 0 <= ms - 1 < len(hist):
                ag1 = str(hist[ms - 1].get("name") or hist[ms - 1].get("role") or "").strip()
                if ag1.lower() == m_agent.lower() or m_agent.lower() in ag1.lower() or ag1.lower() in m_agent.lower():
                    step_matches_1idx += 1

        print(f"  History lengths: min={min(lengths)}, max={max(lengths)}, mean={sum(lengths)/len(lengths):.1f}")
        print(f"  mistake_step: min={min(ms_values)}, max={max(ms_values)}, count(ms==0)={ms_zero_count}")
        print(f"  Entry keys seen: {sorted(all_entry_keys)}")
        print(f"  Agent match at history[ms] (0-indexed): {step_matches_0idx}/{len(files)}")
        print(f"  Agent match at history[ms-1] (1-indexed): {step_matches_1idx}/{len(files)}")
        print(f"  Sample agents: {sorted(sample_agents)[:10]}")

        # Print first 2 instances around mistake_step
        for fp in files[:2]:
            data = json.loads(fp.read_text(encoding="utf-8"))
            ms = int(data["mistake_step"])
            hist = data["history"]
            print(f"  [{fp.name}] mistake_agent={data['mistake_agent']!r}, mistake_step={ms!r}, reason={str(data.get('mistake_reason',''))[:110]!r}")
            for idx in range(max(0, ms - 1), min(len(hist), ms + 2)):
                h = hist[idx]
                print(f"    idx={idx}: role={h.get('role')!r}, name={h.get('name')!r}, content[:90]={str(h.get('content',''))[:90]!r}")


if __name__ == "__main__":
    d = download_who_and_when()
    inspect_schema(d)
