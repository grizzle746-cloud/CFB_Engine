import re
from pathlib import Path

p = Path("engine.py")
src = p.read_text(encoding="utf-8")

shim = """
def cli_ticket_ev(args: argparse.Namespace) -> None:
    \"""
    Temporary shim: ticket-ev lives in tools/ticket_ev.py.
    Keeps engine CLI working; if invoked, tries to delegate, else prints how to run it.
    \"""
    try:
        import importlib, sys
        tev = importlib.import_module("tools.ticket_ev")
        if hasattr(tev, "main"):
            argv = ["tools/ticket_ev.py"]
            if getattr(args, "provider_config", None): argv += ["--provider-config", args.provider_config]
            if getattr(args, "ticket", None):          argv += ["--ticket", args.ticket]
            if getattr(args, "export", None):          argv += ["--export", args.export]
            if getattr(args, "dist_export", None):     argv += ["--dist-export", args.dist_export]
            sys.argv = argv
            return tev.main()
    except Exception:
        pass
    raise SystemExit(
        "ticket-ev moved: run directly:\\n"
        "  python .\\\\tools\\\\ticket_ev.py --provider-config .\\\\cfg\\\\provider.pick6.json "
        "--ticket .\\\\data\\\\ticket.from_board.csv --export .\\\\out\\\\ticket_ev.csv "
        "--dist-export .\\\\out\\\\ticket_dist.csv"
    )
"""

# Insert shim immediately *before* def _build_arg_parser(
pat = re.compile(r"\ndef\s+_build_arg_parser\(", re.DOTALL)
m = pat.search(src)
if not m:
    raise SystemExit("Could not find def _build_arg_parser(")
patched = src[: m.start()] + "\n" + shim + "\n" + src[m.start() :]
p.write_text(patched, encoding="utf-8")
print("Inserted cli_ticket_ev shim.")
