"""Self-check for the MP234 project. Run from the project root:  python check_project.py
This file is only for checking. Do NOT commit it."""
import ast
import glob
import hashlib
import os
import re
import sqlite3
import subprocess

import pandas as pd
import yaml

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS  " if ok else "FAIL  ") + name + (f"   -> {detail}" if detail else ""))


def read(path):
    return open(path, encoding="utf-8", errors="ignore").read()


# ---- A. README, requirements, params, package
for f in ["README.md", "requirements.txt", "params.yaml", "reports/findings.yaml",
          "mlflow.db", "models/model.joblib", "Dockerfile", ".dockerignore",
          ".github/workflows/ci.yml", "k8s/deployment.yaml", "k8s/service.yaml",
          "app/main.py", "predictions/holdout_predictions.csv",
          "data/raw/train.csv.dvc", "data/raw/later.csv.dvc", "data/raw/holdout_features.csv"]:
    check(f"file exists: {f}", os.path.exists(f))

readme = read("README.md")
need = ["G064", "MP234", "S24CSEU1140", "S24CSEU1136", "S24CSEU1134", "S24CSEU0821"]
check("README has group id, problem id, 4 enrolment numbers", all(x in readme for x in need),
      "missing: " + ", ".join(x for x in need if x not in readme))
check("README has no TBD left", "TBD" not in readme)

reqs = [l.strip() for l in read("requirements.txt").splitlines() if l.strip() and not l.startswith("#")]
unpinned = [l for l in reqs if "==" not in l]
check("requirements.txt: every library pinned", not unpinned, str(unpinned[:3]))
check("requirements.txt: no pywin32", not any(l.lower().startswith("pywin32") for l in reqs))
try:
    yaml.safe_load(read("params.yaml"))
    ok = "yaml.safe_load" in "".join(read(p) for p in glob.glob("src/*/*.py"))
    check("params.yaml read with yaml.safe_load in src/", ok)
except Exception as e:
    check("params.yaml loads", False, str(e))

mods = [p for p in glob.glob("src/*/*.py") if not p.endswith("__init__.py") and read(p).strip()]
check("src package has 2 or more non-empty modules", len(mods) >= 2, f"{len(mods)} found")

# ---- B. tests
n_tests, uses_client = 0, False
for p in glob.glob("tests/test_*.py"):
    src = read(p)
    n_tests += sum(1 for n in ast.walk(ast.parse(src))
                   if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
    uses_client = uses_client or "TestClient" in src
check("3 or more tests", n_tests >= 3, f"{n_tests} found")
check("at least one test uses TestClient", uses_client)

# ---- C. DVC
if os.path.exists("data/raw/train.csv"):
    raw = open("data/raw/train.csv", "rb").read()
    dvc = read("data/raw/train.csv.dvc")
    check("train.csv.dvc has the md5 of your train.csv", hashlib.md5(raw).hexdigest() in dvc)
else:
    check("data/raw/train.csv present to compare with DVC hash", False, "copy train.csv into data/raw/")

# ---- E. MLflow
sha = hashlib.sha256(open("data/raw/train.csv", "rb").read()).hexdigest() if os.path.exists("data/raw/train.csv") else None
alias_version = None
db_runs = set()
try:
    db = sqlite3.connect("mlflow.db")
    shas = db.execute("select run_uuid, value from params where key='data_sha256'").fetchall()
    db_runs = {r[0] for r in db.execute("select run_uuid from runs")}
    maes = db.execute("select distinct run_uuid from metrics where lower(key) like '%mae%'").fetchall()
    versions = db.execute("select count(*) from model_versions").fetchone()[0]
    alias = db.execute("select version from registered_model_aliases where alias='champion'").fetchone()
    alias_version = alias[0] if alias else None
    check("MLflow: 3 or more runs with data_sha256", len(shas) >= 3, f"{len(shas)} found")
    check("MLflow: every data_sha256 equals your train.csv hash", bool(sha) and all(v == sha for _, v in shas))
    check("MLflow: runs with an MAE metric", len(maes) >= 3, f"{len(maes)} found")
    check("MLflow: 2 or more model versions", versions >= 2, f"{versions} found")
    check("MLflow: alias champion is set", alias_version is not None, f"version {alias_version}")
except Exception as e:
    check("mlflow.db readable", False, str(e))

# ---- D, E, K. findings.yaml
try:
    f = yaml.safe_load(read("reports/findings.yaml"))
    nulls = []
    for kind, d in f["data_issues"].items():
        if d.get("present") is None:
            nulls.append(kind)
        elif d["present"] is True:
            nulls += [f"{kind}.{k}" for k, v in d.items() if v is None]
    check("findings: data_issues complete (details given where present)", not nulls, str(nulls))
    t, m = f["tracking"], f["monitoring"]
    check("findings: tracking all filled", all(v is not None for v in t.values()), str(t))
    check("findings: best_run_id exists in mlflow.db", t["best_run_id"] in db_runs)
    check("findings: champion_version matches the champion alias", t["champion_version"] == alias_version,
          f"findings={t['champion_version']}, mlflow={alias_version}")
    flat = [m["psi"], m["mae_by_group"]]
    check("findings: monitoring all filled", all(v is not None for d in flat for v in d.values())
          and all(m[k] is not None for k in ["most_drifted_feature", "worst_served_group",
                                              "mae_v1_on_check", "mae_v2_on_check", "decision"]))
    drop = (m["mae_v1_on_check"] - m["mae_v2_on_check"]) / m["mae_v1_on_check"]
    expected = "promote" if drop >= 0.15 else "keep"
    check("findings: decision follows the 15% rule", m["decision"] == expected,
          f"v2 is {drop:.1%} lower, so the rule says '{expected}'")
    check("findings: most drifted = highest PSI", m["most_drifted_feature"] == max(m["psi"], key=m["psi"].get))
    check("findings: worst served = highest MAE", m["worst_served_group"] == max(m["mae_by_group"], key=m["mae_by_group"].get))
except Exception as e:
    check("findings.yaml readable", False, str(e))

# ---- L. predictions
try:
    p = pd.read_csv("predictions/holdout_predictions.csv")
    h = pd.read_csv("data/raw/holdout_features.csv")
    check("predictions: columns are record_id,prediction", list(p.columns) == ["record_id", "prediction"])
    check("predictions: one row per holdout record", len(p) == len(h) and set(p.record_id) == set(h.record_id),
          f"{len(p)} vs {len(h)}")
    check("predictions: no missing values", not p.isna().any().any())
except Exception as e:
    check("predictions readable", False, str(e))

# ---- G. Docker
d = read("Dockerfile")
check("Dockerfile: python:3.12-slim", d.strip().startswith("FROM python:3.12-slim"))
check("Dockerfile: requirements installed before code is copied",
      0 <= d.find("requirements.txt") < d.find("COPY src") if "COPY src" in d else False)
check(".dockerignore is not empty", bool(read(".dockerignore").strip()))

# ---- H. CI
ci = read(".github/workflows/ci.yml")
check("CI: file starts with 'on:'", ci.lstrip().startswith("on:"))
check("CI: triggers on push and runs pytest", "push" in ci and "pytest" in ci)

# ---- I. Kubernetes
try:
    dep = yaml.safe_load(read("k8s/deployment.yaml"))
    svc = yaml.safe_load(read("k8s/service.yaml"))
    c = dep["spec"]["template"]["spec"]["containers"][0]
    check("k8s: Deployment name mp234-api, 3 replicas", dep["metadata"]["name"] == "mp234-api" and dep["spec"]["replicas"] == 3)
    check("k8s: image mp234-api:1.0, container port 8000", c["image"] == "mp234-api:1.0" and c["ports"][0]["containerPort"] == 8000)
    check("k8s: Service name mp234-svc, port 80 to 8000",
          svc["metadata"]["name"] == "mp234-svc" and svc["spec"]["ports"][0]["port"] == 80
          and svc["spec"]["ports"][0]["targetPort"] == 8000)
    labels = dep["spec"]["template"]["metadata"]["labels"]
    check("k8s: Service selector matches Pod labels", svc["spec"]["selector"] == labels == dep["spec"]["selector"]["matchLabels"])
    rp, lp = c["readinessProbe"], c["livenessProbe"]
    check("k8s: both probes on /health, liveness waits longer",
          rp["httpGet"]["path"] == "/health" == lp["httpGet"]["path"]
          and lp["initialDelaySeconds"] > rp["initialDelaySeconds"])
except Exception as e:
    check("k8s files readable", False, str(e))

# ---- git
try:
    st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
    dirty = [l for l in st.splitlines() if "check_project.py" not in l]
    check("git: nothing left uncommitted (ignoring this script)", not dirty, "; ".join(dirty[:4]))
except Exception:
    pass

print(f"\n{sum(results)} of {len(results)} checks passed")
if sum(results) == len(results):
    print("All good. Last step: every member fills the submission form.")
else:
    print("Fix every FAIL line above, commit, push, then run this again.")