"""Aggregate only completed measured runs; keep planned studies visibly pending."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import zipfile
import numpy as np
from .config import Config, digest
from .util import atomic_json


def summarize(output_root):
    root = Path(output_root); report = root/"reports"; report.mkdir(parents=True,exist_ok=True)
    completed = []; pending = []
    keys = ("translation_ade_m","yaw_mae_deg","first_step_translation_error_m","bc_selection_loss")
    for path in sorted((root/"experiments").glob("*/seed_*/status.json")):
        directory = path.parent; status = json.loads(path.read_text())
        if status["status"]!="complete" or not (directory/"test/metrics.json").exists():
            pending.append({"run":str(directory.relative_to(root)),**status}); continue
        metrics = json.loads((directory/"test/metrics.json").read_text())
        cfg = Config(**json.loads((directory/"config.json").read_text()))
        selection = json.loads((directory/"test/selection.json").read_text())
        scientific = {k:v for k,v in cfg.__dict__.items() if k not in {"seed","variant","output_root","temp_root",
            "resume_root","local_parquet_root","allow_download","device","feature_devices","feature_batch_size",
            "decode_workers","session_hours","checkpoint_steps","keep_parquet","bootstrap_samples"}}
        protocol = digest([scientific,selection["identity"]["manifest"],selection["identity"]["source"],selection["identity"]["runtime"]])
        completed.append({"variant":cfg.variant,"seed":cfg.seed,"protocol":protocol,"development_subset":bool(cfg.max_shards),
            "selected_epoch":selection["selected_epoch"],**{key:metrics[key] for key in keys}})
    with (report/"completed_runs.csv").open("w",newline="") as f:
        fields=["variant","seed","protocol","development_subset","selected_epoch",*keys]
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(completed)
    groups=defaultdict(list)
    for row in completed: groups[(row["protocol"],row["variant"])].append(row)
    aggregate=[]
    for (protocol,variant),rows in groups.items():
        entry={"protocol":protocol,"variant":variant,"seeds":sorted(r["seed"] for r in rows),"n":len(rows)}
        for key in keys:
            values=np.array([r[key] for r in rows])
            entry[key+"_mean"]=float(values.mean())
            entry[key+"_std"]=float(values.std(ddof=1)) if len(values)>1 else None
        aggregate.append(entry)
    protocols=sorted({r["protocol"] for r in completed}) or ["pending_protocol"]
    plan=[{"protocol":protocol,"variant":variant,"seed":seed,
        "status":"complete" if any(r["protocol"]==protocol and r["variant"]==variant and r["seed"]==seed and not r["development_subset"] for r in completed) else "pending"}
        for protocol in protocols for variant in ("full","no_jepa","no_language","no_vision","no_state") for seed in (42,43,44)]
    complete_protocols=[protocol for protocol in protocols if all(r["status"]=="complete" for r in plan if r["protocol"]==protocol)]
    atomic_json(report/"summary.json",{"completed":completed,"aggregate":aggregate,"partial_runs":pending,"plan":plan})
    atomic_json(report/"claim_audit.json",{
        "completed_measured_runs":len(completed),"three_seed_suite_complete":bool(complete_protocols),"complete_protocols":complete_protocols,
        "JEPA_architecture":"Frozen-teacher action-conditioned latent prediction participates in the policy path",
        "JEPA_empirical_benefit":"Inspect measured persistence controls and matched no_jepa retraining; no benefit assumed",
        "language_grounding":"Not established by architecture or offline input sensitivity alone",
        "closed_loop_semantic_success":"Separate observed/annotated rollout results required",
        "physical_flight_stability":"Not evaluated by kinematic pose setters",
        "SOTA":"Not evaluated; requires comparable protocols and reproduced baselines"})
    destination=root/"waypoint_imitation_reports.zip"; temporary=destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            relative=path.relative_to(root)
            if not path.is_file() or path in (destination,temporary): continue
            if relative.parts[0] in ("features","episodes","pending_snapshots","source"): continue
            if path.suffix in (".pt",".tmp",".copying"): continue
            archive.write(path,relative)
    os.replace(temporary,destination)
    return {"completed_runs":len(completed),"pending_or_partial_runs":len(pending),"report_zip":str(destination),
        "resume_warning":"The report ZIP excludes features and optimizer checkpoints. Save the entire working output to resume."}
