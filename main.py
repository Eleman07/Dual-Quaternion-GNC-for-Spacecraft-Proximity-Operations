import argparse
from gnc.simulation import run_mission, run_all

def main():
    ap = argparse.ArgumentParser(description="Project80_DQ_GNC")
    ap.add_argument("--scenario", choices=["tracking", "rendezvous", "docking", "all"], default="all")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.scenario == "all":
        res = run_all(args.out)
        print("Done:", ", ".join(res.keys()))
    else:
        res = run_mission(args.scenario, args.out)
        print("Done:", args.scenario)
        print("CSV:", res["csv"])
        print("Figures:", res["fig_dir"])

if __name__ == "__main__":
    main()
