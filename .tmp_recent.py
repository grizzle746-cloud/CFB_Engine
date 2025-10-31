import sqlite3, datetime
con = sqlite3.connect(r".\data\pick6.db"); cur = con.cursor()
since = (datetime.datetime.utcnow() - datetime.timedelta(minutes=3)).isoformat()
n = cur.execute("select count(*) from offers where created_at >= ?", (since,)).fetchone()[0]
print("Rows in last 3 minutes:", n)
