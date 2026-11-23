"""Summarize measured benchmark/ISE/live records into tables and an SVG plot."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"PC"))
from accelerator_bench import describe, write_csv


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def name_for(run,row):
    if row["backend"]=="cpu":
        return "CPU FP32"
    hw=run["hardware"]
    return f"FPGA {hw['firmware']} P{hw['lanes']}"


def row_title(row):
    return f"{row['variant']} | {row['unit']} {row['batch']} | credit {row['credit'] or '-'}"


def plot(path, rows):
    width=1050
    height=78+30*len(rows)
    left=435
    max_rate=max((max(row["eyes_per_s"],row["kernel_eyes_per_s"] or 0) for row in rows),default=1)
    scale=(width-left-120)/max_rate
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#1b252c">',
           '<text x="18" y="24" font-size="19" font-weight="bold">Measured eye throughput</text>',
           '<text x="18" y="46" font-size="12">Blue: prepared-input request, eyes/s. Green: model or CNN kernel, eyes/s. Linear scale.</text>']
    for i,row in enumerate(rows):
        y=65+i*30
        label=escape(row_title(row))
        lines.append(f'<text x="18" y="{y+13}" font-size="12">{label}</text>')
        for rate,color,offset in ((row["eyes_per_s"],"#275d8f",0),(row["kernel_eyes_per_s"],"#26856b",11)):
            if rate is None:
                continue
            lines.append(f'<rect x="{left}" y="{y+offset}" width="{rate*scale:.2f}" height="8" fill="{color}"/>')
            lines.append(f'<text x="{left+rate*scale+5:.2f}" y="{y+offset+8}" font-size="10">{rate:.1f}</text>')
    lines.append("</g></svg>")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def pair_speedups(runs):
    result=[]
    for i,run in enumerate(runs):
        for fpga in [r for r in run["summary"] if r["backend"]=="fpga"]:
            same=lambda r:(r["unit"],r["batch"])==(fpga["unit"],fpga["batch"])
            candidates=[("CPU versus board",run,r,"cpu_model_ms_median") for r in run["summary"]
                        if r["backend"]=="cpu" and same(r) and r["credit"]==fpga["credit"]]
            for kind,base_report,base,key in candidates:
                scopes=(("kernel",base[key],fpga["compute_ms_median"]),
                        ("prepared-input request",base["elapsed_ms_median"],fpga["elapsed_ms_median"]))
                for scope,t_base,t_new in scopes:
                    if t_new>0:
                        result.append(dict(comparison=kind,scope=scope,unit=fpga["unit"],batch=fpga["batch"],credit=fpga["credit"],
                                           baseline=name_for(base_report,base),candidate=name_for(run,fpga),
                                           baseline_median_ms=t_base,candidate_median_ms=t_new,speedup=t_base/t_new,run=i+1))
    return result


def live_summary(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    if not rows:
        return {"path":str(path),"frames":0}
    span=(int(rows[-1]["capture_ns"])-int(rows[0]["capture_ns"]))/1e9
    completed_pairs=sum(all(row[eye+"_state"]!="UNAVAILABLE" for eye in ("left","right")) for row in rows)
    item=dict(path=str(path),backend=rows[0]["backend"],frames=len(rows),valid_pairs=completed_pairs,
              captured_time_span_s=span,valid_pairs_per_capture_second=completed_pairs/span if span else None,
              stale_frames=sum(row["stale"]=="True" for row in rows),
              frame_id_gaps=sum(int(row["frame_gap"]) for row in rows),
              error_frames=sum(bool(row["error"]) for row in rows))
    for field in ("preprocessing_ms","queue_ms","frame_age_ms","inference_envelope_ms"):
        source = ({row["batch"]:row for row in rows}.values() if field=="inference_envelope_ms" else rows)
        item[field]=describe([float(row[field]) for row in source if row[field]])
    return item


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,action="append",required=True,help="Benchmark report.json, repeat for multiple boards")
    p.add_argument("--build",type=Path,action="append",default=[],help="ISE build.json")
    p.add_argument("--live",type=Path,action="append",default=[],help="Optional camera/ROI CSV")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    runs=[load(path) for path in a.run]
    if any(run["status"]!="PASS" for run in runs):
        p.error("Only complete PASS benchmark records can be compared. Inspect the failed raw record.")
    measured=[dict(**row,run=index,variant=name_for(run,row)) for index,run in enumerate(runs,1) for row in run["summary"]]
    builds=[dict(path=str(path),**load(path)) for path in a.build]
    resource_keys=("path","lanes","status","timing_met","lut","ff","dsp","bram18","bram9","reported_fmax_mhz")
    resources=[{key:build.get(key) for key in resource_keys} for build in builds]
    speedups=pair_speedups(runs)
    split_pairs=[]
    for index,run in enumerate(runs,1):
        checks=run.get("checks",{})
        if "cpu_pair_ms" not in checks:
            continue
        split_pairs.append(dict(run=index,**checks))
        cpu=checks["cpu_pair_ms"]
        timings=[("cpu", "CPU FP32", cpu)]
        if checks["right_backend"] == "physical_fpga":
            hybrid=checks["physical_hybrid_pair_ms"]
            variant=f"CPU left + FPGA P{run['hardware']['lanes']} right"
            timings.append(("hybrid", variant, hybrid))
            speedups.append(dict(run=index,comparison="CPU versus split eyes",scope="prepared pair through joined decisions",
                                 unit="eye pair",batch=1,credit=None,baseline="CPU FP32",candidate=variant,
                                 baseline_median_ms=cpu["median"],candidate_median_ms=hybrid["median"],speedup=checks["measured_speedup"]))
        for backend,variant,timing in timings:
            pairs_per_second=1000/timing["mean"]
            measured.append(dict(run=index,backend=backend,variant=variant,unit="eye pair",batch=1,credit=None,
                                 complete_frames=timing["n"],eyes=2*timing["n"],elapsed_ms_median=timing["median"],
                                 elapsed_ms_p95=timing["p95"],complete_frames_per_s=pairs_per_second,
                                 eyes_per_s=2*pairs_per_second,kernel_eyes_per_s=None))
    live=[live_summary(path) for path in a.live]
    a.output.mkdir(parents=True,exist_ok=False)
    write_csv(a.output/"timing.csv",measured)
    write_csv(a.output/"speedups.csv",speedups)
    write_csv(a.output/"ise.csv",resources)
    plot(a.output/"throughput.svg",measured)
    (a.output/"combined.json").write_text(json.dumps(dict(timing=measured,speedups=speedups,split_pairs=split_pairs,builds=resources,live=live),
                                  indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Measurements from supplied run records","","| Run | Backend | Batch unit | Batch | Credit | Median request (ms) | p95 request (ms) | Eyes/s | Paired frames/s |",
           "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in measured:
        pairs=row["complete_frames_per_s"]
        lines.append(f"| {row['run']} | {row['variant']} | {row['unit']} | {row['batch']} | {row['credit'] or '-'} | "
                     f"{row['elapsed_ms_median']:.3f} | {row['elapsed_ms_p95']:.3f} | "
                     f"{row['eyes_per_s']:.2f} | {'-' if pairs is None else f'{pairs:.2f}'} |")
    lines.extend(["","Prepared-input timings include backend input handling. CPU model and FPGA CNN cycles are reported separately in timing.csv.",
                  "A speedup below 1 means the candidate took longer for that scope. Compare rows with the same workload."])
    if split_pairs:
        modes={"cpu":"CPU baseline", "rtl_simulation":"RTL replay (functional check)", "physical_fpga":"physical FPGA"}
        lines.extend(["", "| Run | Right eye | Complete input pairs | Incomplete frames skipped | Right-eye score mismatches | Joined state mismatches |",
                      "|---:|---|---:|---:|---:|---:|"])
        for item in split_pairs:
            errors=[item[k] for k in ("right_fpga_logit_mismatches","paired_state_mismatches")]
            lines.append(f"| {item['run']} | {modes[item['right_backend']]} | {item['paired_frames']} | {item['incomplete_frames_skipped']} | "
                         + " | ".join(str(n) if n is not None else '-' for n in errors) + " |")
    if speedups:
        lines.extend(["","| Baseline | Candidate | Scope | Batch unit | Batch | Credit | Speedup |",
                      "|---|---|---|---|---:|---:|---:|"])
        for r in speedups:
            lines.append(f"| {r['baseline']} | {r['candidate']} | {r['scope']} | {r['unit']} | "
                         f"{r['batch']} | {r['credit'] or '-'} | {r['speedup']:.3f} |")
    (a.output/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(a.output)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
