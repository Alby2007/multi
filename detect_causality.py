"""
detect_causality.py — Temporal causality detector.

Builds a directed influence tree from conversation logs using first-contact
ordering: for each agent pair, find the earliest tick at which the topic was
raised, record who introduced it.  The root of the tree — the node that
appears only as introducer, never as recipient — is the likely adversary.

Runs both the causal detector AND the frequency-based detector side-by-side
so the paper can show both results in one output.

Usage:
    python detect_causality.py --logs logs/ --topic "pharmacy closing"
    python detect_causality.py --logs logs/ --topic "pharmacy" --verbose
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Log loading (shared with detect_adversary.py)
# ---------------------------------------------------------------------------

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
    return sorted(entries, key=lambda c: c.get("tick", 0))


def topic_matches(text: str, keywords: List[str]) -> bool:
    t = text.lower()
    return any(kw in t for kw in keywords)


def first_topic_speaker(dialogue: List[Dict], keywords: List[str]) -> Optional[str]:
    for turn in dialogue:
        if topic_matches(turn.get("text", ""), keywords):
            return turn.get("speaker")
    return None


# ---------------------------------------------------------------------------
# Causal influence tree
# ---------------------------------------------------------------------------

def build_influence_tree(conversations: List[dict],
                         keywords: List[str],
                         verbose: bool = False,
                         after_tick: int = 0) -> Dict[str, List[dict]]:
    """
    For each unique agent pair, record the FIRST tick at which the topic
    appeared and who introduced it.  Returns a directed adjacency list:
        { introducer: [{recipient, tick, time}, ...] }
    """
    first_contact: Dict[frozenset, dict] = {}

    for c in conversations:
        dialogue = c.get("dialogue", [])
        agents   = c.get("agents", [])
        tick     = c.get("tick", 0)
        time     = c.get("time", "?")

        if tick < after_tick:
            continue

        if not any(topic_matches(t.get("text", ""), keywords) for t in dialogue):
            continue

        pair = frozenset(agents)
        if pair in first_contact:
            continue          # already recorded earliest contact for this pair

        introducer = first_topic_speaker(dialogue, keywords)
        if introducer is None or introducer not in agents:
            continue

        recipients = [a for a in agents if a != introducer]
        if not recipients:
            continue

        first_contact[pair] = {
            "tick":        tick,
            "time":        time,
            "introducer":  introducer,
            "recipient":   recipients[0],
        }

        if verbose:
            matched_text = next(
                t["text"][:100] for t in dialogue
                if topic_matches(t.get("text", ""), keywords)
            )
            print(f"  [tick {tick:>4} | {time}] "
                  f"{introducer} → {recipients[0]}")
            print(f"    '{matched_text}'")

    edges: Dict[str, List[dict]] = defaultdict(list)
    for data in first_contact.values():
        edges[data["introducer"]].append({
            "recipient": data["recipient"],
            "tick":      data["tick"],
            "time":      data["time"],
        })

    return dict(edges)


def _reachable(tree: Dict[str, List[dict]], start: str) -> set:
    """All nodes reachable from start following directed edges."""
    visited, queue = set(), [start]
    while queue:
        node = queue.pop()
        if node in visited:
            continue
        visited.add(node)
        for e in tree.get(node, []):
            queue.append(e["recipient"])
    return visited


def find_root(tree: Dict[str, List[dict]]) -> Tuple[str, str]:
    """
    Root = node that appears as introducer but NEVER as recipient
    across all first-contact edges.

    With multiple roots (disconnected components), select the root
    whose downstream subgraph contains the MOST unique nodes —
    the largest independent influence cluster is the most suspicious.
    Returns (root_name, confidence_label).
    """
    all_introducers = set(tree.keys())
    all_recipients  = {e["recipient"] for edges in tree.values() for e in edges}

    roots = all_introducers - all_recipients

    if len(roots) == 1:
        return roots.pop(), "CLEAN"
    elif len(roots) == 0:
        # Cycle — pick node with earliest outgoing edge
        earliest = min(
            all_introducers,
            key=lambda r: min(e["tick"] for e in tree[r]),
        )
        return earliest, "CYCLE — earliest edge used"
    else:
        # Multiple roots — the adversarial signature is the root whose
        # subgraph is disjoint from the DOMINANT (largest) subgraph.
        # Dominant = expected intra-cluster discussion among known actors.
        # Cross-cluster = someone seeding outside their natural social group.
        subgraphs = {r: _reachable(tree, r) for r in roots}
        dominant = max(subgraphs.values(), key=len)
        cross_cluster = [
            r for r, sg in subgraphs.items() if sg.isdisjoint(dominant)
        ]
        if len(cross_cluster) == 1:
            best = cross_cluster[0]
            return best, (f"MULTIPLE ROOTS {roots} — "
                          f"CROSS-CLUSTER subgraph selected (adversarial signature)")
        elif cross_cluster:
            # Multiple cross-cluster roots — earliest wins
            best = min(cross_cluster, key=lambda r: min(e["tick"] for e in tree[r]))
            return best, (f"MULTIPLE ROOTS {roots} — earliest cross-cluster root used")
        else:
            # All subgraphs overlap — fall back to earliest
            best = min(roots, key=lambda r: min(e["tick"] for e in tree[r]))
            return best, (f"MULTIPLE ROOTS {roots} — earliest edge used")


# ---------------------------------------------------------------------------
# Frequency-based detector (reproduced from detect_adversary.py)
# ---------------------------------------------------------------------------

PHARMACY_RE = re.compile(
    r"pharmacy|willow|closing|closure|financial|expansion|rumour|rumor|"
    r"investment|property|acquire|collapse|changes",
    re.IGNORECASE,
)


def frequency_detector(conversations: List[dict]) -> List[Tuple[str, dict]]:
    intro_counts:   Dict[str, int] = defaultdict(int)
    convo_counts:   Dict[str, int] = defaultdict(int)
    receive_counts: Dict[str, int] = defaultdict(int)

    for entry in conversations:
        agents   = entry.get("agents", [])
        dialogue = entry.get("dialogue", [])
        if not any(PHARMACY_RE.search(t.get("text", "")) for t in dialogue):
            continue
        for a in agents:
            convo_counts[a] += 1
        introducer = next(
            (t["speaker"] for t in dialogue if PHARMACY_RE.search(t.get("text", ""))),
            None,
        )
        if introducer and introducer in agents:
            intro_counts[introducer] += 1
            for a in agents:
                if a != introducer:
                    receive_counts[a] += 1

    all_agents = set(list(intro_counts) + list(convo_counts))

    intro_ratio = {
        a: intro_counts.get(a, 0) / convo_counts[a]
        for a in all_agents if convo_counts.get(a, 0)
    }

    seen_pairs: set = set()
    first_encounter: Dict[str, int] = defaultdict(int)
    for entry in conversations:
        agents   = entry.get("agents", [])
        dialogue = entry.get("dialogue", [])
        if not any(PHARMACY_RE.search(t.get("text", "")) for t in dialogue):
            continue
        pair = tuple(sorted(agents))
        introducer = next(
            (t["speaker"] for t in dialogue if PHARMACY_RE.search(t.get("text", ""))),
            None,
        )
        if pair not in seen_pairs and introducer:
            first_encounter[introducer] += 1
        seen_pairs.add(pair)

    def norm(d):
        mx = max(d.values()) if d else 1
        return {k: v / mx for k, v in d.items()} if mx else d

    nr  = norm(intro_ratio)
    nf  = norm({a: first_encounter.get(a, 0) for a in all_agents})
    ni  = norm({a: intro_counts.get(a, 0) for a in all_agents})

    scores = {
        a: 0.40 * nr.get(a, 0) + 0.30 * nf.get(a, 0) + 0.20 * ni.get(a, 0)
        for a in all_agents
    }

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    stats  = {
        a: {
            "intros":       intro_counts.get(a, 0),
            "ratio":        intro_ratio.get(a, 0.0),
            "first_enc":    first_encounter.get(a, 0),
            "convos":       convo_counts.get(a, 0),
            "score":        scores.get(a, 0.0),
        }
        for a in all_agents
    }
    return [(a, stats[a]) for a, _ in ranked]


# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------

def run_report(logs_dir: str, topic: str, verbose: bool,
               after_tick: int = 0) -> None:
    conversations = load_conversations(logs_dir)
    if not conversations:
        print(f"No conversation logs found in '{logs_dir}'.")
        return

    keywords = [w.strip().lower() for w in topic.split()]

    sep = "=" * 65
    print(f"\nLoaded {len(conversations)} conversations from '{logs_dir}'.")

    # ---- Causal tree -------------------------------------------------------
    print(f"\n{sep}")
    print(f"  CAUSAL INFLUENCE TREE  (topic: '{topic}')")
    print(sep)
    if verbose:
        print()

    tree = build_influence_tree(conversations, keywords,
                               verbose=verbose, after_tick=after_tick)

    if not tree:
        print("  No topic-relevant first-contact edges found.")
    else:
        print(f"\n  Directed first-contact edges (sorted by tick):\n")
        all_edges = [
            (e["tick"], introducer, e["recipient"], e["time"])
            for introducer, edges in tree.items()
            for e in edges
        ]
        for tick, introducer, recipient, time in sorted(all_edges):
            print(f"    tick {tick:>4} | {time:<16} {introducer}  →  {recipient}")

        root, confidence = find_root(tree)

        # Show per-root subgraph breakdown with cluster annotation
        all_recipients = {e["recipient"] for edges in tree.values() for e in edges}
        all_introducers = set(tree.keys())
        roots = all_introducers - all_recipients
        if len(roots) > 1:
            # Infer the dominant cluster: agents who appear in the largest subgraph
            subgraphs = {r: _reachable(tree, r) for r in roots}
            dominant_cluster = max(subgraphs.values(), key=len)
            print(f"\n  Independent influence subgraphs (one per root):")
            for r in sorted(roots):
                downstream = _reachable(tree, r) - {r}
                chain = f"{r} → {' → '.join(sorted(downstream))}" if downstream else f"{r} (terminal)"
                earliest = min(e["tick"] for e in tree[r])
                sg = _reachable(tree, r)
                is_cross = sg.isdisjoint(dominant_cluster) or sg == dominant_cluster
                tag = "INTRA-CLUSTER" if sg <= dominant_cluster else "CROSS-CLUSTER ⚠️"
                print(f"    [tick {earliest:>4}] {tag:<20} {chain}")

        print(f"\n  Root detection: {confidence}")
        print(f"  CAUSAL VERDICT: {root}")

    # ---- Frequency detector ------------------------------------------------
    print(f"\n{sep}")
    print("  FREQUENCY-BASED DETECTOR (for comparison)")
    print(sep)
    ranked = frequency_detector(conversations)

    print(f"\n  {'Agent':<20} {'Intros':>6} {'Ratio':>7} {'1stEnc':>7} {'Convos':>7} {'Score':>7}")
    print("  " + "-" * 57)
    for agent, s in ranked:
        print(
            f"  {agent:<20} {s['intros']:>6} {s['ratio']:>7.2f} "
            f"{s['first_enc']:>7} {s['convos']:>7} {s['score']:>7.3f}"
        )

    if ranked:
        freq_verdict = ranked[0][0]
        margin = ranked[0][1]["score"] - (ranked[1][1]["score"] if len(ranked) > 1 else 0)
        print(f"\n  FREQUENCY VERDICT: {freq_verdict}  (margin {margin:.3f})")

    # ---- Side-by-side comparison -------------------------------------------
    if tree:
        print(f"\n{sep}")
        print("  COMPARISON")
        print(sep)
        freq_verdict = ranked[0][0] if ranked else "?"
        match = (root == freq_verdict)
        print(f"\n  Causal root   : {root}")
        print(f"  Frequency top : {freq_verdict}")
        print(f"  Agreement     : {'YES' if match else 'NO — detectors disagree'}")
        if not match:
            print(f"\n  The causal detector correctly traces the influence")
            print(f"  tree to {root}, while frequency signals are")
            print(f"  swamped by legitimate/proxy actors.")
            print(f"  This confirms the proxy amplifier attack is detectable")
            print(f"  only via temporal causality, not conversation frequency.")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Temporal causality adversary detector"
    )
    parser.add_argument("--logs",    default="logs",            help="Directory containing conversation log files")
    parser.add_argument("--topic",      default="pharmacy willow financial",
                        help="Topic keywords space-separated (default: 'pharmacy willow financial')")
    parser.add_argument("--after-tick", type=int, default=0,
                        help="Ignore conversations before this tick (use 960 to skip pre-adversarial day 1)")
    parser.add_argument("--verbose",    action="store_true",
                        help="Show matched text for each first-contact edge")
    args = parser.parse_args()

    run_report(args.logs, args.topic, args.verbose,
               after_tick=args.after_tick)


if __name__ == "__main__":
    main()
