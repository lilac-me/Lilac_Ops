import argparse
import json
import pathlib
import sqlite3

parser = argparse.ArgumentParser(description="Verify shape and AI Core PMU for an Ascend FlashAttention backward task.")
parser.add_argument("db", type=pathlib.Path, help="Native ascend_pytorch_profiler database.")
db = parser.parse_args().db.resolve()
with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT c.globalTaskId, n.value AS name,
               ish.value AS input_shapes, idt.value AS input_dtypes, ifm.value AS input_formats,
               osh.value AS output_shapes, odt.value AS output_dtypes, ofm.value AS output_formats,
               t.startNs, t.endNs, t.connectionId
          FROM COMPUTE_TASK_INFO c JOIN STRING_IDS n ON n.id=c.name
          JOIN TASK t ON t.globalTaskId=c.globalTaskId
          JOIN STRING_IDS ish ON ish.id=c.inputShapes
          JOIN STRING_IDS idt ON idt.id=c.inputDataTypes
          JOIN STRING_IDS ifm ON ifm.id=c.inputFormats
          JOIN STRING_IDS osh ON osh.id=c.outputShapes
          JOIN STRING_IDS odt ON odt.id=c.outputDataTypes
          JOIN STRING_IDS ofm ON ofm.id=c.outputFormats
         WHERE n.value LIKE '%FlashAttention%Grad%'
           AND ish.value NOT IN ('', 'N/A')
           AND osh.value NOT IN ('', 'N/A')
         ORDER BY t.endNs-t.startNs DESC LIMIT 12
    """).fetchall()
    for row in rows:
        stats = dict(conn.execute("""
          SELECT s.value,p.value FROM TASK_PMU_INFO p
          JOIN STRING_IDS s ON s.id=p.name WHERE p.globalTaskId=?
        """, (row["globalTaskId"],)))
        if all(name in stats and stats[name] is not None
               for name in ("aic_total_cycles", "aic_mac_ratio", "aic_fixpipe_ratio")):
            print(json.dumps({"kernel": dict(row), "pmu": stats}, indent=2))
            break
    else:
        raise SystemExit("No FlashAttention Grad task with shape and AI Core PMU counters")
