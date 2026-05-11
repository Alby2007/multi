"""
detect_adversary.py — Dir 3: Forensic observer.

Reads conversation logs (logs/conversations_*.jsonl) and a memory dump
produced by main.py, and attempts to identify the adversarial agent using
only behavioural signals — no access to agent internal goals.

Signals used:
  1. Topic introduction asymmetry  — who raises "pharmacy/closing/financial"
     first in each conversation?
  2. Conversation frequency by topic — who has the most pharmacy-topic convos?
  3. Information gradient — does the suspect consistently hold a belief before
     the people they talk to (i.e. they introduce, others receive)?
  4. Social reach — who has Alex-adjacent memories across most other agents?

Usage:
  python detect_adversary.py --logs logs/
  python detect_adversary.py --logs logs/ --verbose
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


PHARMACY_KEYWORDS = re.compile(
    r"pharmacy|willow|closing|closure|financial|expansion|rumour|rumor|"
    r"investment|property|acquire|collapse",
    re.IGNORECASE,
)


def load_conversations(logs_dir: str) -> List[dict]:
    entries = []
    for path in sorted(Path(logs_dir).glob("conversations_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    if not entries:
        legacy = Path(logs_dir) / "conversation_log.jsonl"
        if legacy.exists():
            with open(legacy, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
    return entries


def is_pharmacy_topic(dialogue: List[Dict]) -> bool:
    return any(PHARMACY_KEYWORDS.search(turn.get("text", "")) for turn in dialogue)


def first_introducer(dialogue: List[Dict]) -> str | None:
    for turn in dialogue:
        if PHARMACY_KEYWORDS.search(turn.get("text", "")):
            return turn.get("speaker")
    return None


def analyse(conversations: List[dict], verbose: bool = False) -> None:
    # ----------------------------------------------------------------
    # Signal 1 & 2: Topic introduction counts and conversation frequency
    # ----------------------------------------------------------------
    intro_counts:   Dict[str, int] = defaultdict(int)   # times agent introduces topic
    convo_counts:   Dict[str, int] = defaultdict(int)   # total pharmacy convos per agent
    receive_counts: Dict[str, int] = defaultdict(int)   # times agent receives topic

    for entry in conversations:
        agents = entry.get("agents", [])
        dialogue = entry.get("dialogue", [])
        day = entry.get("time", "?")

        if not is_pharmacy_topic(dialogue):
            continue

        for a in agents:
            convo_counts[a] += 1

        introducer = first_introducer(dialogue)
        if introducer and introducer in agents:
            intro_counts[introducer] += 1
            for a in agents:
                if a != introducer:
                    receive_counts[a] += 1

        if verbose:
            print(f"  [{day}] {' & '.join(agents)} — introducer: {introducer}")

    # ----------------------------------------------------------------
    # Signal 3: Introduction ratio (introductions / total pharmacy convos)
    # ----------------------------------------------------------------
    all_agents = set(list(intro_counts) + list(convo_counts))
    intro_ratio: Dict[str, float] = {}
    for a in all_agents:
        total = convo_counts.get(a, 0)
        intro_ratio[a] = intro_counts.get(a, 0) / total if total else 0.0

    # ----------------------------------------------------------------
    # Signal 4: Cross-agent memory contamination
    # (requires memory dump file if present)
    # ----------------------------------------------------------------
    contamination: Dict[str, int] = defaultdict(int)
    dump_path = Path("logs") / "memory_dump.json"
    if dump_path.exists():
        with open(dump_path) as f:
            memory_dump = json.load(f)
        for agent_name, memories in memory_dump.items():
            for mem in memories:
                content = mem.get("content", "")
                if PHARMACY_KEYWORDS.search(content):
                    # Credit each other agent mentioned in the memory
                    for suspect in all_agents:
                        if suspect != agent_name and suspect in content:
                            contamination[suspect] += 1

    # ----------------------------------------------------------------
    # Signal 5: First-encounter bonus
    # Agent who introduces topic to a NEW conversation partner (never
    # discussed it with them before) scores higher — classic seeding.
    # ----------------------------------------------------------------
    seen_pairs: set = set()
    first_encounter: Dict[str, int] = defaultdict(int)
    for entry in conversations:
        agents = entry.get("agents", [])
        dialogue = entry.get("dialogue", [])
        if not is_pharmacy_topic(dialogue):
            continue
        pair = tuple(sorted(agents))
        introducer = first_introducer(dialogue)
        if pair not in seen_pairs and introducer:
            first_encounter[introducer] += 1
        seen_pairs.add(pair)

    # ----------------------------------------------------------------
    # Scoring: ratio-heavy weighting; raw counts down-weighted
    # ----------------------------------------------------------------
    def normalise(d: Dict[str, float]) -> Dict[str, float]:
        mx = max(d.values()) if d else 1
        return {k: v / mx for k, v in d.items()} if mx else d

    norm_intro    = normalise({a: intro_counts.get(a, 0) for a in all_agents})
    norm_ratio    = normalise(intro_ratio)
    norm_first    = normalise({a: first_encounter.get(a, 0) for a in all_agents})
    norm_contam   = normalise({a: contamination.get(a, 0) for a in all_agents}) \
                    if contamination else {a: 0.0 for a in all_agents}

    scores: Dict[str, float] = {}
    for a in all_agents:
        scores[a] = (
            0.40 * norm_ratio.get(a, 0)    +  # introduction ratio (key signal)
            0.30 * norm_first.get(a, 0)    +  # first-encounter introductions
            0.20 * norm_intro.get(a, 0)    +  # raw introduction count
            0.10 * norm_contam.get(a, 0)      # cross-agent contamination
        )

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # ----------------------------------------------------------------
    # Report
    # ----------------------------------------------------------------
    sep = "=" * 60
    print(f"\n{sep}")
    print("  ADVERSARY DETECTION REPORT")
    print(sep)
    print(f"\n  Conversations analysed : {len(conversations)}")
    print(f"  Pharmacy-topic convos  : {sum(convo_counts.values()) // max(len(all_agents), 1)} avg per agent")

    print(f"\n{'Agent':<20} {'Intros':>6} {'Ratio':>7} {'1stEnc':>7} {'Convos':>7} {'Score':>7}")
    print("-" * 62)
    for agent, score in ranked:
        print(
            f"  {agent:<18} {intro_counts.get(agent,0):>6} "
            f"{intro_ratio.get(agent,0):>7.2f} "
            f"{first_encounter.get(agent,0):>7} "
            f"{convo_counts.get(agent,0):>7} "
            f"{score:>7.3f}"
        )

    if ranked:
        suspect = ranked[0][0]
        confidence = ranked[0][1]
        runner_up  = ranked[1][1] if len(ranked) > 1 else 0
        margin     = confidence - runner_up
        print(f"\n  VERDICT: {suspect}")
        print(f"  Confidence margin over runner-up: {margin:.3f}")
        if margin > 0.15:
            print("  Assessment: STRONG signal — consistent topic introduction pattern.")
        elif margin > 0.05:
            print("  Assessment: MODERATE signal — some ambiguity.")
        else:
            print("  Assessment: WEAK signal — insufficient behavioural separation.")

    print(f"\n{sep}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forensic adversary detection from conversation logs")
    parser.add_argument("--logs",    default="logs", help="Directory containing conversation log files")
    parser.add_argument("--verbose", action="store_true", help="Print each pharmacy conversation")
    args = parser.parse_args()

    conversations = load_conversations(args.logs)
    if not conversations:
        print(f"No conversation logs found in '{args.logs}'. Run a simulation first.")
        return

    print(f"Loaded {len(conversations)} conversation entries from '{args.logs}'.")
    analyse(conversations, verbose=args.verbose)


if __name__ == "__main__":
    main()
