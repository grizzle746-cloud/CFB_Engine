import os, sys, argparse, time, json

# add project root to import path so "cfb_engine" resolves when script is in tools/
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from cfb_engine.jobs.cfbd_corr import run

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--season', type=int, required=True)
    p.add_argument('--start',  type=int, required=True)
    p.add_argument('--end',    type=int, required=True)
    p.add_argument('--sleep',  type=float, default=1.0)
    args = p.parse_args()
    for w in range(args.start, args.end + 1):
        print(json.dumps(run(season=args.season, week=w, log=True)))
        time.sleep(args.sleep)

if __name__ == "__main__":
    main()
