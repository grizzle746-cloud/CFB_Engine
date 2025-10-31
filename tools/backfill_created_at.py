import os, sqlite3
db = os.getenv("DB_PATH","./data/pick6.db")
con = sqlite3.connect(db)
cur = con.cursor()

before = cur.execute("select count(*) from pick6_rows where created_at is null or created_at=''").fetchone()[0]
print("NULL created_at before:", before)

# Prefer last_updated; otherwise set to current UTC
cur.execute("""
  update pick6_rows
     set created_at = coalesce(last_updated, strftime('%Y-%m-%d %H:%M:%S','now'))
   where created_at is null or created_at=''
""")
con.commit()

after = cur.execute("select count(*) from pick6_rows where created_at is null or created_at=''").fetchone()[0]
print("NULL created_at after:", after)

con.close()
