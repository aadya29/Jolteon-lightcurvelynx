"""Record raw alerts from a Lasair Kafka topic to JSONL and summarise their photometry lists.

Read-only: a fresh consumer group, earliest retained offset, stops after --n messages or --timeout seconds.
    python seldon/scripts/record_lasair_topic.py --topic lasair_201DrewsLSSTvariables --n 500 --out seldon/results/lasair_recordings
"""
import argparse, json, time, uuid
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer

ap = argparse.ArgumentParser()
ap.add_argument("--topic", required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--timeout", type=float, default=300)
ap.add_argument("--out", required=True)
ap.add_argument("--server", default="lasair-lsst-kafka.lsst.ac.uk:9092")
a = ap.parse_args()

c = Consumer({"bootstrap.servers": a.server, "group.id": f"jolteon_rec_{uuid.uuid4().hex[:8]}",
              "auto.offset.reset": "earliest", "enable.auto.commit": False})
c.subscribe([a.topic])
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
path = out / f"{a.topic}.jsonl"
t0, n = time.time(), 0
with open(path, "w") as fh:
    while n < a.n and time.time() - t0 < a.timeout:
        m = c.poll(5.0)
        if m is None or m.error():
            if m is not None and m.error(): print("kafka:", m.error())
            continue
        fh.write(m.value().decode() + "\n"); n += 1
c.close()
print(f"recorded {n} messages from {a.topic} in {time.time()-t0:.0f}s -> {path}")

recs = [json.loads(l) for l in open(path)]
if recs:
    print("top-level keys:", sorted(recs[0])[:40])
    for key in ["diaSourcesList", "diaForcedSourcesList"]:
        L = []
        for r in recs:
            v = r.get(key) or (r.get("alert") or {}).get(key)
            L.append(len(v) if v is not None else -1)
        L = np.array(L)
        print(f"{key}: present {np.mean(L>=0):.2f}; lengths min/median/90%/max = "
              f"{L[L>=0].min() if (L>=0).any() else None}/{np.median(L[L>=0]) if (L>=0).any() else None}/"
              f"{np.percentile(L[L>=0],90) if (L>=0).any() else None}/{L.max()}; frac >=32: {np.mean(L>=32):.2f}")
    fs = (recs[0].get("diaForcedSourcesList") or (recs[0].get("alert") or {}).get("diaForcedSourcesList") or [])
    if fs:
        span = [max(x["midpointMjdTai"] for x in ((r.get("alert") or {}).get("diaForcedSourcesList") or [])) -
                min(x["midpointMjdTai"] for x in ((r.get("alert") or {}).get("diaForcedSourcesList") or [])) for r in recs if (r.get("alert") or {}).get("diaForcedSourcesList")]
        print("forced-photometry time span (days) median/90%/max:", np.median(span), np.percentile(span, 90), np.max(span))
