"""python -m bench equal_time|per_query|throughput|variant ..."""
import argparse
import sys

from .common import single_thread


def parse(argv):
    ap = argparse.ArgumentParser(prog="bench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    eq = sub.add_parser("equal_time", help="equal wall-clock protocol")
    eq.add_argument("--suite", choices=["benchmark", "pools", "scaling", "dense"], required=True)
    eq.add_argument("--backend", choices=["numpy", "numpy-fast", "jax"], default="numpy")
    eq.add_argument("--budgets", default=None, help="comma list of seconds, or 'auto' (RDPO at its anchor budget); default per suite")
    eq.add_argument("--reps", type=int, default=0, help="replications (default per suite)")
    eq.add_argument("--workers", type=int, default=2)
    eq.add_argument("--phase", choices=["all", "timing", "reps", "summary"], default="all")
    eq.add_argument("--shard", default=None, help="i/W (internal)")
    eq.add_argument("--clock", choices=["cpu", "wall"], default=None, help="cpu = process time (default on CPU), wall = perf_counter (default on accelerators)")
    eq.add_argument("--only", default=None, help="substring filter on cell ids")
    eq.add_argument("--timing-reps", type=int, default=3)
    eq.add_argument("--train-paths", type=int, default=0, help="paths for the amortised policy (default: anchor budget)")
    pq = sub.add_parser("per_query", help="equal paths: accuracy and seconds per query")
    pq.add_argument("--suite", choices=["benchmark", "pools", "scaling", "dense"], default="benchmark")
    pq.add_argument("--backend", choices=["numpy", "numpy-fast", "jax"], default="numpy")
    pq.add_argument("--reps", type=int, default=0)
    pq.add_argument("--only", default=None)
    pq.add_argument("--queries", default="1,10,100", help="amortisation horizons Q")
    va = sub.add_parser("variant", help="before / after of an RDPO training change, paired with the published run")
    va.add_argument("--suite", choices=["benchmark", "pools", "scaling", "dense", "per_query", "throughput"], required=True)
    va.add_argument("--variant", choices=["fallback", "overshoot", "both"], required=True)
    va.add_argument("--workers", type=int, default=2)
    va.add_argument("--phase", choices=["all", "timing", "reps", "summary"], default="all")
    va.add_argument("--shard", default=None, help="i/W (internal)")
    va.add_argument("--only", default=None, help="substring filter on cell ids (timing)")
    va.add_argument("--n", type=int, default=16384)
    th = sub.add_parser("throughput", help="rollout / fit speed of the backends")
    th.add_argument("--backend", default="all")
    th.add_argument("--n", type=int, default=16384)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    single_thread()
    if args.cmd == "equal_time":
        from . import suites
        if args.budgets is None:
            args.budgets = suites.DEFAULT_BUDGETS[args.suite]
        else:
            args.budgets = args.budgets.split(",")
        if args.clock is None:
            args.clock = "wall" if args.backend == "jax" and _accelerated() else "cpu"
        from . import equal_time
        equal_time.main(args)
    elif args.cmd == "variant":
        from . import variants
        variants.main(args)
    elif args.cmd == "per_query":
        from . import per_query
        per_query.main(args)
    else:
        from . import throughput
        throughput.main(args)


def _accelerated():
    try:
        import jax
        return any(d.platform != "cpu" for d in jax.devices())
    except Exception:
        return False


if __name__ == "__main__":
    main()
