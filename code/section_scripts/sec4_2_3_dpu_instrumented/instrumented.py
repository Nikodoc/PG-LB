import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
from sys import path

HOST = Path("/Users/lsk/Desktop/论文/experiment")
BASE = HOST / "results/revision_reviewer1_20261117/timing_near_default"
OUTPUT = Path(__file__).resolve().parent
path.insert(0, str(HOST))
from ucf.engine import Simulator
import experiments.dpu as matched
from ucf.workload import tape_hash

class MeasuredSimulator(Simulator):
    stat_instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.captured_busy = [dict(front=0.0, delivery=0.0, service=0.0) for _ in self.nodes]
        self.queue_integral = [[0.0, 0.0] for _ in self.nodes]
        self.queue_clock = [self.c.warmup for _ in self.nodes]
        self.request_service_wait = {}
        self.stat_instances.append(self)

    def record_queue_size(self, j, time):
        clipped = max(self.c.warmup, min(time, self.c.duration))
        elapsed = clipped - self.queue_clock[j]
        assert elapsed >= -1e-10
        for b in (0,1):
            self.queue_integral[j][b] += elapsed * len(self.nodes[j].queues[b+1])
        self.queue_clock[j] = clipped

    def queue_cpu(self, j, stage, rid):
        self.record_queue_size(j, self.time)
        super().queue_cpu(j, stage, rid)

    def start_cpu(self, j):
        nd = self.nodes[j]
        was_busy = nd.busy
        self.record_queue_size(j, self.time)
        super().start_cpu(j)
        if not was_busy and nd.busy:
            rid, stage = nd.task
            interval = max(0.0, min(nd.until, self.c.duration) - max(self.time, self.c.warmup))
            self.captured_busy[j][stage] += interval
            if stage == "service":
                assert rid not in self.request_service_wait
                self.request_service_wait[rid] = self.time - self.enqueued[rid]

    def stat_record(self):
        for i in range(len(self.nodes)):
            self.record_queue_size(i, self.c.duration)
        warm, end = self.c.warmup, self.c.duration
        per_node = end - warm
        by_node = [dict(
            node=i,
            util_front_percent=100.*b["front"]/per_node,
            util_delivery_percent=100.*b["delivery"]/per_node,
            util_service_percent=100.*b["service"]/per_node,
            util_total_percent=100.*sum(b.values())/per_node,
            queue_L=self.queue_integral[i][0]/per_node,
            queue_T=self.queue_integral[i][1]/per_node,
        ) for i,b in enumerate(self.captured_busy)]
        assert all(0 <= r["util_total_percent"] <= 100.0 + 1e-9 for r in by_node)
        aggregate = {key:mean(r[key] for r in by_node) for key in by_node[0] if key!="node"}
        for bucket, label in [(0,"L"), (1,"T")]:
            ids = [r.id for r in self.tape if r.bucket==bucket and warm <= r.arrival < end and r.id in self.done]
            assert all(rid in self.request_service_wait for rid in ids)
            wait = [self.request_service_wait[rid] for rid in ids]
            assert min(wait) >= 0
            aggregate.update({f"completed_{label}":len(ids), f"service_wait_{label}_ms":mean(wait)})
        return dict(seed=self.seed,path=self.path,tape_sha256=tape_hash(self.tape), **aggregate, per_node=by_node)

def work(seed):
    MeasuredSimulator.stat_instances.clear()
    matched.Simulator = MeasuredSimulator
    output = matched.matched_job(("reference",{"load":.88},seed,HOST/"artifacts/model_release",HOST/"artifacts/calibration_narrow",OUTPUT/"matched"))
    assert len(MeasuredSimulator.stat_instances)==2
    stats = sorted([s.stat_record() for s in MeasuredSimulator.stat_instances],key=lambda row:row["path"])
    for o, summary in zip(output, stats):
        assert o["path"]==summary["path"]
        ref=BASE/"02_cpu_dpu/reference"/str(seed)/o["path"]
        expected=json.loads((ref/"metrics.json").read_text())
        reference_tape=json.loads((ref/"provenance.json").read_text())["tape_sha256"]
        assert summary["tape_sha256"]==reference_tape
        for key in ("mean_latency_ms","mean_front_ms","host_front_work","critical_failure","throughput_work_per_ms","critical_requests","rejected","cohort_completed"):
            assert abs(expected[key]-o[key])<=1e-12, (seed,o["path"],key,expected[key],o[key])
        summary["mean_latency_ms"]=o["mean_latency_ms"]
    (OUTPUT/f"seed_{seed}.json").write_text(json.dumps(stats,indent=2))
    return stats

def main():
    manifest=json.loads((BASE/"path_sensitivity_manifest.json").read_text())
    for name,h in manifest["hashes"].items():
        if name=="run_near_default_path.py":continue
        assert hashlib.sha256((HOST/name).read_bytes()).hexdigest()==h, name
    outcomes=[]
    with ProcessPoolExecutor(max_workers=6) as exe:
        for f in as_completed([exe.submit(work,s) for s in manifest["seeds"]]):
            stats=f.result()
            outcomes.extend(stats)
            print("matched",stats[0]["seed"],[r["mean_latency_ms"] for r in stats], flush=True)
    outcomes.sort(key=lambda o:(o["seed"],o["path"]))
    (OUTPUT/"stats.json").write_text(json.dumps(outcomes,indent=2))
    fields=[k for k in outcomes[0] if k not in ("seed","path","tape_sha256","per_node")]
    for label in ("CPU","DPU"):
        subset=[r for r in outcomes if r["path"]==label]
        print(label)
        for key in fields:
            series=[r[key] for r in subset]
            print(f"{key}: {mean(series):.8f} ± {stdev(series):.8f}")

if __name__=="__main__":
    main()
