import os
import py_compile

bad=[]
for root, _, files in os.walk("."):
    for f in files:
        if f.endswith(".py"):
            p = os.path.join(root, f)
            try:
                py_compile.compile(p, doraise=True)
            except Exception as e:
                print(p, "->", e.__class__.__name__, e)
                bad.append(p)
print("BAD:", len(bad))
