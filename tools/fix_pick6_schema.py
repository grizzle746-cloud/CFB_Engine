import os, sqlite3
db = os.getenv("DB_PATH","./data/pick6.db")
con = sqlite3.connect(db); cur = con.cursor()

# Show current columns
cols = {r[1] for r in cur.execute("PRAGMA table_info(pick6_rows)")}
print("before cols:", sorted(cols))

# Add column (no default) if missing
if "created_at" not in cols:
    cur.execute("ALTER TABLE pick6_rows ADD COLUMN created_at TEXT")
    con.commit()
    print("added created_at")

# Backfill any NULL/empty with last_updated or now()
cur.execute("""
UPDATE pick6_rows
SET created_at = COALESCE(created_at, last_updated, strftime('%Y-%m-%d %H:%M:%S','now'))
WHERE created_at IS NULL OR created_at = ''
""")
con.commit()

# Show final shape + any remaining nulls (should be 0)
cols_after = {r[1] for r in cur.execute("PRAGMA table_info(pick6_rows)")}
nulls = cur.execute("SELECT COUNT(*) FROM pick6_rows WHERE created_at IS NULL OR created_at = ''").fetchone()[0]
print("after cols:", sorted(cols_after))
print("remaining NULL/empty created_at:", nulls)

con.close()
