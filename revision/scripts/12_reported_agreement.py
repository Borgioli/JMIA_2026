"""Verify the paper's RASRAG agreement coefficient using the historical source."""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, shutil, sys
HERE=Path(__file__).resolve().parent
DEFAULT=HERE.parent / "agreement"
ap=argparse.ArgumentParser()
ap.add_argument("--source",type=Path,default=DEFAULT)
ap.add_argument("--out",type=Path,default=None)
a=ap.parse_args();source=a.source
meta=json.loads((source/"provenance.json").read_text())
for name,digest in meta["files"].items():
    assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest,name
spec=importlib.util.spec_from_file_location("historical_agreement",source/"calibrate_kalpha.py")
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
matrix=module.load_csv_matrix(source/"rasrag_calibrated_ratings.csv")
assert matrix.shape==(305,3)
alpha=module.krippendorff_alpha_interval(matrix)
assert abs(alpha-meta["reproduced_RASRAG_alpha"])<1e-12
assert round(alpha,3)==meta["reported_RASRAG_alpha"]
print(f"RASRAG calibrated-score interval alpha: {alpha:.15f}; reported: {alpha:.3f}")
if a.out:
    a.out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/"reported_alpha.csv",a.out/"krippendorff_alpha.csv")
    (a.out/"agreement_verification.json").write_text(json.dumps({"RASRAG_point_estimate_reproduced":True,"reproduced_alpha":alpha,"reported_alpha":round(alpha,3),"confidence_intervals_recomputed":False},indent=2)+"\n")
