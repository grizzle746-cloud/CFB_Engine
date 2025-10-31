import sqlite3, os
db = r".\data\pick6.db"
con = sqlite3.connect(db)
cur = con.cursor()
league = "cfb"
total  = cur.execute("select count(*) from offers where league=?",(league,)).fetchone()[0]
by_mkt = cur.execute("select market, count(*) from offers where league=? group by market order by 2 desc",(league,)).fetchall()
players= cur.execute("select count(distinct player_name) from offers where league=?",(league,)).fetchone()[0]
last5  = cur.execute("select offer_id, created_at from offers where league=? order by created_at desc limit 5",(league,)).fetchall()
print(f"DB: {total} rows, {players} distinct players")
print("By market:"); [print(" ", m, c) for m,c in by_mkt]
print("Last 5:");    [print(" ", oid, ts) for oid, ts in last5]
