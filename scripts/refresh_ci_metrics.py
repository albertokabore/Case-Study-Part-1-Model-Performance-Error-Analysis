"""Add omitted metric intervals using saved predictions; never refit or retune.

Run after an existing full study: python scripts/refresh_ci_metrics.py
"""

from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.bootstrap import bootstrap_metric_cis
from credit_risk.config import Config
from credit_risk.data import load_modeling_data, make_split
from credit_risk.experiments import export_summary
from credit_risk.metrics import CostModel, metric_functions
from credit_risk.models import MODEL_LABELS


def main():
    cfg = Config()
    results = {p.stem: joblib.load(p) for p in (cfg.output_dir / "cache").glob("*.joblib")
               if p.stem != "final_model"}
    final = results["final"]
    md = load_modeling_data(cfg)
    y = md.y.to_numpy()[make_split(md.y, cfg).test]
    label = MODEL_LABELS[results["models"]["decisions"]["best_model"]]
    p = final["test_proba"][label]
    costs = final["cost_model"]
    cost = CostModel(fn_cost=costs["fn_cost_usd"], fp_cost=costs["fp_cost_usd"])
    for key, rule, seed_offset, filename in (
        ("ci_f1_threshold", "f1_optimal", 17, "08_test_bootstrap_ci_f1_threshold"),
        ("ci_cost_threshold", "cost_optimal", 19, "08_test_bootstrap_ci_cost_threshold"),
    ):
        fns = metric_functions(final["thresholds"][label][rule], cost)
        missing = {name: fn for name, fn in fns.items() if name not in final[key].index}
        if missing:
            added, _ = bootstrap_metric_cis(y, p, missing, cfg.n_bootstrap_ci, cfg.ci_level,
                                           cfg.jackknife_groups, cfg.seed + seed_offset)
            final[key] = pd.concat([final[key], added])
        final[key].to_csv(cfg.tables_dir / f"{filename}.csv", float_format="%.6g")
        print(final[key].loc[["log_loss", "cost_per_loan_usd"]].to_string(), flush=True)
    joblib.dump(final, cfg.output_dir / "cache" / "final.joblib", compress=3)
    ctx = {"results": results}
    for result in results.values():
        ctx.update(result.get("decisions", {}))
    export_summary(cfg, ctx)


if __name__ == "__main__":
    main()
