#!/usr/bin/env python
"""
s00_reuse.py -- reuse QE / Phonopy / Meep results of earlier runs (called by run_all.sh).

Looks for results in this folder, then in OAM_REUSE_FROM (folders separated by ':'), then in
every sibling folder of this one (newest first), and copies the first ones that fit:

  materials  outputs/materials/{hdpe,si_hr}.json (+ outputs/qe/ without scratch, s03 figure)
             = the QE + Phonopy eps(f) of the plates and mirrors (s01-s03). They do not depend
             on the design frequency (the free-carrier loss of Si is kept as a conductivity and
             re-evaluated at FREQ_GHZ). Reused if their QE / phonon settings match (files of
             older runs carry no fingerprint: their damping, density and resistivity are read
             from the file and compared).
  slab       outputs/materials/s04_closed_loop.json   (s04 Meep check)  - same f0, material
  mirror     outputs/mirror/mirror_bb.npz + json      (s05 Meep mirror) - same f0, band, layers,
                                                                          resolution and eps
Meep results of the earlier single-frequency pipelines (273 GHz, narrow band) do not fit and
are recomputed (minutes).

  python s00_reuse.py            copy what fits, write outputs/reuse.json and outputs/reuse_skip.txt
  OAM_REUSE=0                    reuse nothing (everything is recomputed)
"""
import glob
import importlib
import json
import os
import shutil
import sys

import oam_common as C

HERE = C.ROOT
OUT = C.OUT
os.makedirs(OUT, exist_ok=True)
state = {}


def say(*a):
    print("  ", *a, flush=True)


def candidates():
    seen, out = set(), []
    extra = [p for p in os.environ.get("OAM_REUSE_FROM", "").split(":") if p.strip()]
    parent = os.path.dirname(HERE)
    sib = [d for d in glob.glob(os.path.join(parent, "*")) if os.path.isdir(os.path.join(d, "outputs"))]
    sib.sort(key=lambda d: -os.path.getmtime(os.path.join(d, "outputs")))
    for d in extra + sib:
        d = os.path.abspath(os.path.expanduser(d))
        if d == HERE or d in seen or not os.path.isdir(os.path.join(d, "outputs")):
            continue
        seen.add(d)
        out.append(d)
    return out


def close(a, b, rel=1e-6):
    try:
        return abs(float(a) - float(b)) <= rel * max(1.0, abs(float(b)))
    except Exception:
        return a == b


def same(fp_old, fp_new):
    """Compare two fingerprints; returns (ok, first difference)."""
    for k, v in fp_new.items():
        if k not in fp_old:
            return False, f"{k} missing"
        o = fp_old[k]
        if isinstance(v, (list, tuple)):
            if json.dumps(o) != json.dumps(v):
                try:
                    flat = lambda x: [y for z in x for y in (z if isinstance(z, list) else [z])]
                    fo, fv = flat(o), flat(v)
                    if len(fo) == len(fv) and all(close(a, b) if not isinstance(b, str) else a == b
                                                  for a, b in zip(fo, fv)):
                        continue
                except Exception:
                    pass
                return False, f"{k}: {o} vs {v}"
        elif not close(o, v):
            return False, f"{k}: {o} vs {v}"
    return True, ""


def materials_ok(dirpath):
    """Both material files exist and were made with the current settings."""
    p = {n: os.path.join(dirpath, "outputs", "materials", f"{n}.json") for n in ("hdpe", "si_hr")}
    if not all(os.path.exists(v) for v in p.values()):
        return False, "not there"
    try:
        d = {n: json.load(open(v)) for n, v in p.items()}
    except Exception as e:
        return False, f"unreadable ({e})"
    fp_new = C.fingerprint("materials")
    if "fingerprint" in d["hdpe"]:
        return same(d["hdpe"]["fingerprint"], fp_new)
    # older runs: check what the files themselves say
    lor = d["hdpe"].get("lorentz", [])
    if lor and not close(lor[0][2], C.GAMMA_THZ_PE * 1e12):
        return False, f"phonon damping {lor[0][2]/1e12:g} THz vs {C.GAMMA_THZ_PE:g} THz"
    if f"rho = {C.RHO_HDPE}" not in d["hdpe"].get("ref", ""):
        return False, "HDPE density differs"
    if f"rho = {C.RHO_SI_OHMCM:g} Ohm cm" not in d["si_hr"].get("ref", ""):
        return False, "Si resistivity differs"
    if C.PE_VDW not in d["hdpe"].get("ref", ""):
        return False, "van der Waals correction differs"
    return True, "older file without fingerprint: damping, density, resistivity, vdW match"


def copy_materials(src):
    dm = os.path.join(OUT, "materials")
    os.makedirs(dm, exist_ok=True)
    for n in ("hdpe", "si_hr"):
        shutil.copy2(os.path.join(src, "outputs", "materials", f"{n}.json"), dm)
    sq = os.path.join(src, "outputs", "qe")
    if os.path.isdir(sq) and not os.path.isdir(os.path.join(OUT, "qe", "pe")):
        shutil.copytree(sq, os.path.join(OUT, "qe"), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("tmp", "*.wfc*", "*.save", "_ph*"))
    f = os.path.join(src, "outputs", "figs", "s03_eps.png")
    if os.path.exists(f):
        os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
        shutil.copy2(f, os.path.join(OUT, "figs"))


def json_fp_ok(path, kind, key="fingerprint"):
    if not os.path.exists(path):
        return False, "not there"
    try:
        d = json.load(open(path))
    except Exception as e:
        return False, f"unreadable ({e})"
    if key not in d:
        return False, "older file without fingerprint (other design / band)"
    return same(d[key], C.fingerprint(kind))


print("=" * 78)
print("s00_reuse  QE / Phonopy / Meep results of earlier runs")
print("=" * 78)
if os.environ.get("OAM_REUSE", "1").strip() in ("0", "no", "false", "off"):
    say("OAM_REUSE=0: nothing is reused, every step is computed here")
    json.dump(dict(disabled=True), open(os.path.join(OUT, "reuse.json"), "w"), indent=1)
    open(os.path.join(OUT, "reuse_skip.txt"), "w").write("")
    sys.exit(0)

cands = candidates()
say(f"searching this folder and {len(cands)} other folder(s): "
    + ", ".join(os.path.basename(c) for c in cands[:8]) + (" ..." if len(cands) > 8 else ""))

# ---- 1) materials (s01-s03)
ok, why = materials_ok(HERE)
if ok:
    state["materials"] = dict(status="here", note=why)
else:
    for c in cands:
        ok2, why2 = materials_ok(c)
        if ok2:
            copy_materials(c)
            state["materials"] = dict(status="copied", source=c, note=why2)
            break
        elif why2 != "not there":
            say(f"materials in {os.path.basename(c)} not used: {why2}")
    else:
        state["materials"] = dict(status="missing", note=why)
importlib.reload(C)            # the material model now comes from the (copied) files

# ---- 2) s04 slab check and 3) s05 mirror (Meep)
items = (("slab", [("outputs/materials/s04_closed_loop.json", "outputs/materials"),
                   ("outputs/figs/s04_closed_loop.png", "outputs/figs")],
          "outputs/materials/s04_closed_loop.json"),
         ("mirror", [("outputs/mirror/mirror_bb.npz", "outputs/mirror"),
                     ("outputs/mirror/mirror_rt.json", "outputs/mirror"),
                     ("outputs/figs/s05_mirror.png", "outputs/figs")],
          "outputs/mirror/mirror_rt.json"))
if state["materials"]["status"] == "missing":
    for kind, _, _ in items:
        state[kind] = dict(status="missing", note="needs the materials first")
else:
    for kind, files, key in items:
        ok, why = json_fp_ok(os.path.join(HERE, key), kind)
        if ok and all(os.path.exists(os.path.join(HERE, f)) for f, _ in files if not f.endswith(".png")):
            state[kind] = dict(status="here")
            continue
        for c in cands:
            ok2, why2 = json_fp_ok(os.path.join(c, key), kind)
            if not ok2 and why2 != "not there":
                say(f"{kind} in {os.path.basename(c)} not used: {why2}")
            need = [f for f, _ in files if not f.endswith(".png")]
            if ok2 and all(os.path.exists(os.path.join(c, f)) for f in need):
                for f, dst in files:
                    if os.path.exists(os.path.join(c, f)):
                        os.makedirs(os.path.join(HERE, dst), exist_ok=True)
                        shutil.copy2(os.path.join(c, f), os.path.join(HERE, dst))
                state[kind] = dict(status="copied", source=c)
                break
        else:
            state[kind] = dict(status="missing", note=why)

skip = []
if state["materials"]["status"] != "missing":
    skip += ["s01", "s02", "s03"]
if state["slab"]["status"] != "missing":
    skip.append("s04")
if state["mirror"]["status"] != "missing":
    skip.append("s05")
what = dict(materials="QE + Phonopy eps(f) of HDPE and Si (s01-s03)",
            slab="Meep slab check (s04)", mirror="Meep broadband mirror (s05)")
for k, v in state.items():
    src = f" from {v['source']}" if v.get("source") else ""
    msg = dict(here="already here", copied="REUSED" + src, missing="not found -> computed in this run")[v["status"]]
    say(f"{what[k]:46s} {msg}" + (f"  ({v['note']})" if v.get("note") and v["status"] != "here" else ""))
json.dump(state, open(os.path.join(OUT, "reuse.json"), "w"), indent=1)
open(os.path.join(OUT, "reuse_skip.txt"), "w").write(" ".join(skip))
say("steps skipped because their results are reused: " + (" ".join(skip) if skip else "none"))
