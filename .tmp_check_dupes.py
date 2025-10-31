import sqlite3, pprint
con = sqlite3.connect(r".\data\pick6.db")
cur = con.cursor()
rows = cur.execute("""
  SELECT league, market, player_name, threshold, COUNT(*) c
  FROM offers
  GROUP BY league, market, player_name, threshold
  HAVING c > 1
""").fetchall()
con.close()
print(rows)
