import sqlite3

db = r".\data\pick6.db"
con = sqlite3.connect(db)
cur = con.cursor()

# Remove duplicates: keep newest row per (league, market, player_name, threshold)
cur.executescript("""
DELETE FROM offers
WHERE rowid NOT IN (
  SELECT MAX(rowid)
  FROM offers
  GROUP BY league, market, player_name, threshold
);
""")

# Canonicalize offer_id to drop trailing .0
cur.executescript("""
UPDATE offers
SET offer_id = player_name || ':' || market || ':' ||
  CASE WHEN threshold = CAST(threshold AS INTEGER)
       THEN CAST(CAST(threshold AS INTEGER) AS TEXT)
       ELSE CAST(threshold AS TEXT)
  END;
""")

# Try to create the unique index (ok if already exists)
cur.executescript("""
CREATE UNIQUE INDEX IF NOT EXISTS uq_offer4
ON offers (league, market, player_name, threshold);
""")

con.commit()
con.close()
print("Dedup complete; unique index ensured; offer_id canonicalized.")
