"""Copy appointments from the JSON files into a vaanidesk.db, then show them."""
import json

import studio

db = studio.database()  # creates the tables if they are missing
agents = {a["id"] for a in db.agents()}
default = "clinic" if "clinic" in agents else db.agents()[0]["id"]

for path in studio.HERE.glob("appointments*.json"):
    agent_id = path.stem.partition("_")[2]
    if agent_id not in agents:
        agent_id = default
    for a in json.loads(path.read_text(encoding="utf-8")):
        # OR IGNORE: running this twice does not create duplicates.
        db.write(("INSERT OR IGNORE INTO appointments VALUES (?, ?, ?, ?, ?)",
                  (agent_id, a["name"], a["phone"], a["day"], a["time"])))
    print(f"Read {path.name}")

print("\nAppointments in the database:")
for row in db.rows("""SELECT a.business, p.name, p.phone, p.day, p.time
                      FROM appointments p JOIN agents a ON a.id = p.agent_id
                      ORDER BY p.day, p.time"""):
    print(" | ".join(row.values()))