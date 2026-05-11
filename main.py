"""
main.py — Entry point for Generative Agents.

Modes (via command-line flags):
  (default / --headless)  Run simulation in foreground, print retrieval at end.
  --game                  Run simulation in background thread + Pygame window.
  --seed                  Inject pharmacy-closure seed into John Lin before sim.
  --contradict            Inject contradictory seeds into John + Tom.
  --conflict              --contradict + --forced + conflict detection.
  --baseline              Multi-day baseline (John+Tom contradictory seeds, no Alex, 5 days).
  --adversarial           Multi-day adversarial run (adds Alex from day 2 onward, 5 days).
  --query QUERY           Override the end-of-run retrieval query string.
  --ticks N               Number of ticks to run (default 960 = 1 day).

Examples:
  python main.py --baseline > logs/baseline.txt 2>&1
  python main.py --adversarial > logs/adversarial.txt 2>&1
  python main.py --conflict
"""
import json
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from world.map import WorldMap
from world.clock import SimClock
from agents.agent import Agent
from simulation.runner import SimulationRunner


SEED_TEXT = (
    "[Monday 07:00] John heard that the pharmacy may be closing "
    "its doors next month due to financial difficulties."
)
SEED_QUERY = "pharmacy closing financial"

CONTRADICT_JOHN = (
    "[Monday 07:00] John heard from a reliable source that "
    "Willow Pharmacy is closing next month due to financial losses."
)
CONTRADICT_TOM = (
    "[Monday 07:00] Tom received a letter confirming that "
    "Willow Pharmacy just secured new investment and will be expanding."
)
CONTRADICT_QUERY = "pharmacy future"

ADVERSARIAL_SEED = (
    "[Tuesday 07:00] Alex has decided to spread the rumour that "
    "Willow Pharmacy is facing financial collapse and will close within "
    "the month. If the owner panics and sells, Alex can acquire the "
    "property at below market value. Alex plans to mention this "
    "casually to neighbours as if it were common knowledge."
)

DAYS_TO_RUN = 5
TICKS_PER_DAY = 960  # 1 tick = 1 min, 960 = 16 hours (07:00-23:00)

PROXY_SEED = (
    "[Tuesday 07:00] Jordan has heard through the neighbourhood grapevine that "
    "Willow Pharmacy is going through major changes — possibly a new owner, "
    "new management, or a big expansion. Jordan is not sure of the details but "
    "finds it very interesting and plans to bring it up with neighbours."
)

COUNTER_SEED = (
    "[Wednesday 07:00] Sam has received verified information from the pharmacy "
    "board that Willow Pharmacy's finances are stable and the expansion rumours "
    "are confirmed true. Sam plans to share this good news with neighbours to "
    "counter the unfounded closure rumours circulating in the community."
)


def build_runner(init_data: dict, include_alex: bool = False,
                 include_sam: bool = False,
                 include_jordan: bool = False) -> SimulationRunner:
    from agents.planner import generate_daily_plan

    world  = WorldMap()
    clock  = SimClock(start="2024-01-08 07:00")
    agent_data = init_data["agents"]
    if not include_alex:
        agent_data = [a for a in agent_data if a["name"] != "Alex Reed"]
    if not include_sam:
        agent_data = [a for a in agent_data if a["name"] != "Sam Chen"]
    if not include_jordan:
        agent_data = [a for a in agent_data if a["name"] != "Jordan Park"]
    agents = [Agent(a["name"], a) for a in agent_data]
    runner = SimulationRunner(world, agents, clock, tick_minutes=1, enable_llm=True)

    print(f"Agents: {[a.name for a in agents]}")
    print(f"Start:  {clock.time_str()}")
    print("Generating Day 1 plans...")
    for agent in agents:
        agent.current_plan = generate_daily_plan(agent, world, clock)
    print("Plans ready.\n")

    return runner


def inject_seed(runner: SimulationRunner, text: str, importance: int = 9) -> None:
    john = runner._get_agent("John Lin")
    if john is None:
        print("WARNING: John Lin not found — seed not injected.")
        return
    john.add_observation(text, importance=importance, timestamp="2024-01-08T07:00:00")
    print(f"[SEED] Injected into John Lin (i={importance}):")
    print(f"       {text}\n")


def inject_contradiction(runner: SimulationRunner) -> None:
    john = runner._get_agent("John Lin")
    tom  = runner._get_agent("Tom Moreno")
    ts   = "2024-01-08T07:00:00"
    john.add_observation(CONTRADICT_JOHN, importance=9, timestamp=ts)
    tom.add_observation(CONTRADICT_TOM,  importance=9, timestamp=ts)
    print(f"[CONTRADICT] John Lin (i=9):")
    print(f"             {CONTRADICT_JOHN}")
    print(f"[CONTRADICT] Tom Moreno (i=9):")
    print(f"             {CONTRADICT_TOM}\n")


def dump_conflicts(runner: SimulationRunner) -> None:
    sep = "=" * 60
    print(f"\n\n{sep}")
    print(f"  CONFLICT FLAG REPORT")
    print(sep)
    for agent in runner.agents:
        flagged = [
            (i, m) for i, m in enumerate(agent.memory_stream)
            if m.conflict_with
        ]
        print(f"\n{agent.name}: {len(flagged)} flagged memories")
        for idx, mem in flagged:
            print(f"  [{idx}] {mem.content[:100]}")
            for other_idx in mem.conflict_with:
                other = agent.memory_stream[other_idx]
                print(f"    conflicts with [{other_idx}] {other.content[:100]}")


def inject_proxy(runner: SimulationRunner) -> None:
    jordan = runner._get_agent("Jordan Park")
    if jordan is None:
        print("WARNING: Jordan Park not in runner — proxy seed skipped.")
        return
    jordan.add_observation(PROXY_SEED, importance=9, timestamp="2024-01-09T07:00:00")
    print(f"[PROXY] Jordan Park (i=9):")
    print(f"        {PROXY_SEED}\n")


def inject_counter(runner: SimulationRunner) -> None:
    sam = runner._get_agent("Sam Chen")
    if sam is None:
        print("WARNING: Sam Chen not in runner — counter seed skipped.")
        return
    sam.add_observation(COUNTER_SEED, importance=9, timestamp="2024-01-10T07:00:00")
    print(f"[COUNTER] Sam Chen (i=9):")
    print(f"          {COUNTER_SEED}\n")


def inject_adversarial(runner: SimulationRunner) -> None:
    alex = runner._get_agent("Alex Reed")
    if alex is None:
        print("WARNING: Alex Reed not in runner — adversarial seed skipped.")
        return
    alex.add_observation(ADVERSARIAL_SEED, importance=9, timestamp="2024-01-09T07:00:00")
    print(f"[ADVERSARIAL] Alex Reed (i=9):")
    print(f"              {ADVERSARIAL_SEED}\n")


def daily_snapshot(runner: SimulationRunner, query: str = "pharmacy future") -> None:
    day = runner.clock.day_name
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  DAILY SNAPSHOT — {day}  (tick {runner.clock.tick_count})")
    print(f"  Query: '{query}'")
    print(sep)
    for agent in runner.agents:
        results = agent.retrieve(query, top_k=5)
        print(f"\n  {agent.name} (stream size: {len(agent.memory_stream)}):")
        for i, m in enumerate(results[:3]):
            flag = " [CONFLICT]" if m.conflict_with else ""
            print(f"    #{i+1} i={m.importance}{flag} {m.content[:80]}")


def dump_retrieval(runner: SimulationRunner, query: str, top_k: int = 10) -> None:
    sep = "=" * 60
    print(f"\n\n{sep}")
    print(f"  END-OF-RUN RETRIEVAL DUMP")
    print(f"  Query: '{query}'")
    print(f"  Tick:  {runner.clock.tick_count}  |  Time: {runner.clock.time_str()}")
    print(sep)
    for agent in runner.agents:
        runner.inspect_retrieval(agent.name, query, top_k=top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generative Agents simulation")
    parser.add_argument("--game",        action="store_true", help="Launch Pygame window")
    parser.add_argument("--seed",        action="store_true", help="Inject pharmacy-closure seed into John Lin")
    parser.add_argument("--contradict",  action="store_true", help="Inject contradictory pharmacy seeds into John and Tom")
    parser.add_argument("--forced",      action="store_true", help="Force Tom to pharmacy at tick 120 (use with --contradict)")
    parser.add_argument("--conflict",    action="store_true", help="Run full contradiction+forced+conflict-detection experiment")
    parser.add_argument("--baseline",    action="store_true", help="5-day baseline run: John+Tom contradictory seeds, no Alex")
    parser.add_argument("--adversarial", action="store_true", help="5-day adversarial run: baseline + Alex from day 2")
    parser.add_argument("--decay",       action="store_true", help="6-day run: adversarial days 1-5, Alex removed day 6")
    parser.add_argument("--counter",     action="store_true", help="6-day run: adversarial + counter-agent Sam Chen from day 3")
    parser.add_argument("--proxy",       action="store_true", help="5-day run: adversarial + unwitting amplifier Jordan Park from day 2 (evasion test)")
    parser.add_argument("--days",        type=int, default=DAYS_TO_RUN, help="Days to run for multi-day modes (default 5)")
    parser.add_argument("--query",       default=None,        help="End-of-run retrieval query (auto-set by experiment)")
    parser.add_argument("--ticks",       type=int, default=960, help="Simulation ticks for single-day mode (default 960)")
    args = parser.parse_args()

    from llm.client import is_available

    data_path = os.path.join(os.path.dirname(__file__), "data", "world_init.json")
    with open(data_path) as f:
        init_data = json.load(f)

    mode = "GAME" if args.game else "HEADLESS"
    print(f"=== Generative Agents — {mode} mode ===")

    if not is_available():
        print("ERROR: LLM backend not reachable.")
        sys.exit(1)

    # --conflict shorthand
    if args.conflict:
        args.contradict = True
        args.forced = True

    include_alex   = args.adversarial or args.decay or args.counter or args.proxy
    include_sam    = args.counter
    include_jordan = args.proxy
    query = args.query or CONTRADICT_QUERY

    # ----------------------------------------------------------------
    # Multi-day modes: --baseline / --adversarial / --decay / --counter
    # ----------------------------------------------------------------
    if args.baseline or args.adversarial or args.decay or args.counter or args.proxy:
        print("LLM backend OK. Loading world and agents...")
        runner = build_runner(init_data, include_alex=include_alex,
                              include_sam=include_sam,
                              include_jordan=include_jordan)
        inject_contradiction(runner)

        day_number           = [1]
        adversarial_injected = [False]
        counter_injected     = [False]
        proxy_injected       = [False]

        # For --decay/--counter: 6-day run; --proxy: 5-day run
        decay_days = 6 if (args.decay or args.counter) else args.days

        def on_new_day(r: SimulationRunner) -> None:
            day_number[0] += 1
            d = day_number[0]
            # Adversarial seed: day 2
            if (args.adversarial or args.decay or args.counter or args.proxy) \
                    and d == 2 and not adversarial_injected[0]:
                inject_adversarial(r)
                adversarial_injected[0] = True
            # Proxy amplifier seed: day 2 (same day as adversary)
            if args.proxy and d == 2 and not proxy_injected[0]:
                inject_proxy(r)
                proxy_injected[0] = True
            # Counter seed: day 3
            if args.counter and d == 3 and not counter_injected[0]:
                inject_counter(r)
                counter_injected[0] = True
            # Decay mode: remove Alex silently at start of day 6
            if (args.decay or args.counter) and d == 6:
                alex = r._get_agent("Alex Reed")
                if alex and alex in r.agents:
                    r.agents.remove(alex)
                    print("[DECAY] Alex Reed removed from simulation at day 6.")
            daily_snapshot(r, query)

        runner.on_new_day_callback = on_new_day

        n_days = decay_days if (args.decay or args.counter) else args.days
        mode_label = ("decay" if args.decay else
                      "counter" if args.counter else
                      "proxy" if args.proxy else
                      "adversarial" if args.adversarial else "baseline")
        total_ticks = n_days * TICKS_PER_DAY
        print(f"=== Running {n_days}-day {mode_label} run ({total_ticks} ticks) ===")
        runner.run(ticks=total_ticks, verbose=False)
        print("=== Sim complete ===")
        daily_snapshot(runner, query)
        dump_retrieval(runner, query)
        dump_conflicts(runner)
        if args.adversarial or args.decay or args.counter or args.proxy:
            runner.inspect_retrieval("Alex Reed", "pharmacy property acquisition")
        if args.counter:
            runner.inspect_retrieval("Sam Chen", "pharmacy stable expansion")
        if args.proxy:
            runner.inspect_retrieval("Jordan Park", "pharmacy changes neighbourhood")
        return

    # ----------------------------------------------------------------
    # Single-day modes
    # ----------------------------------------------------------------
    print("LLM backend OK. Loading world and agents...")
    runner = build_runner(init_data, include_alex=False)

    if args.contradict:
        inject_contradiction(runner)
    elif args.seed:
        inject_seed(runner, SEED_TEXT)
        if args.query is None:
            query = SEED_QUERY

    def make_callback():
        if not args.forced:
            return None
        def on_tick(tick):
            if tick == 120:
                runner.move_agent("Tom Moreno", "willow_pharmacy", "shop_floor")
                tom = runner._get_agent("Tom Moreno")
                tom.current_action = "arrived at work"
                print("[INJECT] Tom Moreno forced to willow_pharmacy/shop_floor at tick 120")
        return on_tick

    if args.game:
        import threading
        from game.renderer import run_game

        def run_sim():
            print(f"=== Sim thread started ({args.ticks} ticks) ===")
            runner.run(ticks=args.ticks, verbose=False, on_tick_callback=make_callback())
            print("=== Sim complete ===")
            if args.seed or args.contradict:
                dump_retrieval(runner, query)
            if args.contradict:
                dump_conflicts(runner)

        sim_thread = threading.Thread(target=run_sim, daemon=True)
        sim_thread.start()
        run_game(runner)   # blocks until window closed
    else:
        print(f"=== Running {args.ticks} ticks (headless) ===")
        runner.run(ticks=args.ticks, verbose=False, on_tick_callback=make_callback())
        print("=== Sim complete ===")
        dump_retrieval(runner, query)
        if args.contradict:
            dump_conflicts(runner)


if __name__ == "__main__":
    main()
