import local_receiver
from local_receiver import app

print("MODULE FILE:", getattr(local_receiver, "__file__", "unknown"))
print("ROUTES:")
for r in app.routes:
    methods = ",".join(sorted(getattr(r, "methods", [])))
    print(f" - {r.path:20s} {methods}")
