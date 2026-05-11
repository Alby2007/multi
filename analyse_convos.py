"""
analyse_convos.py — Post-run conversation log analyser.

Usage:
    python analyse_convos.py                        # all conversations
    python analyse_convos.py --pair "John Lin" "Tom Moreno"
    python analyse_convos.py --grep pharmacy
    python analyse_convos.py --pair "John Lin" "Tom Moreno" --grep pharmacy
"""
import json
import argparse
import sys
import os

_LOG_DIR  = os.path.join(os.path.dirname(__file__), "logs")
_FALLBACK = os.path.join(os.path.dirname(__file__), "conversation_log.jsonl")


def load_log(day: str = None) -> list:
    entries = []
    if os.path.isdir(_LOG_DIR):
        files = sorted(f for f in os.listdir(_LOG_DIR) if f.startswith("conversations_") and f.endswith(".jsonl"))
        if day:
            files = [f for f in files if day.capitalize() in f]
        for fname in files:
            with open(os.path.join(_LOG_DIR, fname), encoding="utf-8") as f:
                entries.extend(json.loads(l) for l in f if l.strip())
    if not entries and os.path.exists(_FALLBACK):
        with open(_FALLBACK, encoding="utf-8") as f:
            entries = [json.loads(l) for l in f if l.strip()]
    if not entries:
        print("No conversation logs found. Run the simulation first.")
        sys.exit(1)
    return entries


def print_convo(c: dict) -> None:
    print(f"\n=== {c['time']} (tick {c['tick']}) @ {c['location']} ===")
    print(f"    {c['agents'][0]}  <->  {c['agents'][1]}")
    for turn in c["dialogue"]:
        if "speaker" in turn and "text" in turn:
            print(f"  {turn['speaker']}: {turn['text']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair",  nargs=2, metavar=("AGENT_A", "AGENT_B"),
                        help="Filter to conversations between these two agents")
    parser.add_argument("--grep",  metavar="TERM",
                        help="Only show conversations containing this term (case-insensitive)")
    parser.add_argument("--day",   metavar="DAY",
                        help="Only load logs for this day (e.g. Monday, Tuesday)")
    parser.add_argument("--summary", action="store_true",
                        help="Print per-pair conversation count summary only")
    args = parser.parse_args()

    convos = load_log(day=args.day)
    print(f"Total conversations logged: {len(convos)}")

    # Summary mode
    if args.summary:
        from collections import Counter
        counts = Counter(
            tuple(sorted(c["agents"])) for c in convos
        )
        print("\nConversations per pair:")
        for pair, n in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {pair[0]} <-> {pair[1]}: {n}")
        return

    # Filter by pair
    if args.pair:
        target = set(args.pair)
        convos = [c for c in convos if set(c["agents"]) == target]
        print(f"Filtered to {args.pair[0]} <-> {args.pair[1]}: {len(convos)} conversations")

    # Filter by grep term
    if args.grep:
        term = args.grep.lower()
        filtered = []
        for c in convos:
            text = " ".join(
                t.get("text", "") for t in c["dialogue"]
            ).lower()
            if term in text:
                filtered.append(c)
        print(f"Grep '{args.grep}': {len(filtered)} matches")
        convos = filtered

    for c in convos:
        print_convo(c)

    if not convos:
        print("No matching conversations found.")


if __name__ == "__main__":
    main()
