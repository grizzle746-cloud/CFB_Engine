import os, sqlite3
db = os.getenv("DB_PATH","./data/pick6.db")
con = sqlite3.connect(db)
print(list(con.execute("select player_name,prop,stat_name,threshold,league,source,created_at from pick6_rows order by created_at desc,id desc limit 10")))
con.close()
