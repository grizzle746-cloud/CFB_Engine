import sqlite3, os
db = r".\data\pick6.db"
con = sqlite3.connect(db)
cur = con.cursor()
cur.execute("UPDATE offers SET offer_id = TRIM(player_name) || ':' || TRIM(market) || ':' || CAST(threshold AS TEXT) WHERE offer_id LIKE '%is good enough to move foward%'")
print("rows updated:", cur.rowcount)
con.commit()
con.close()
