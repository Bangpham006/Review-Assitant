import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from m13.ai_signal.matcher import evaluate_ai_signal
from m13.contracts.config_loader import load_ontology, load_rules
from m13.demo_data import generate_mvp_sample_dataset
from m13.rules_signal.engine import (
    evaluate_rule_signal,
    evaluate_visibility_signal,
    fuse_and_rank_batch,
)


def main() -> None:
    rules = load_rules(ROOT / "config" / "rules.yaml")
    ontology = load_ontology(ROOT / "config" / "ontology_coco_bdd100k.yaml")

    frames, ai_cache = generate_mvp_sample_dataset(ROOT / "data" / "fixtures")
    scored = []
    for fr in frames:
        v_ai = evaluate_ai_signal(fr, ai_cache.get(fr.frame_id, []), rules, ontology)
        v_rule = evaluate_rule_signal(fr, rules)
        v_vis = evaluate_visibility_signal(fr, rules)
        scored.append((fr, v_ai + v_rule + v_vis))

    queue = fuse_and_rank_batch("mvp_cli_run", scored, rules, budget_pct=20.0)

    out_dir = ROOT / "data" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "mvp_queue.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Rank", "Frame", "RiskScore", "Tier", "InTop20%", "CVAT_DeepLink", "Reasons"])
        for it in queue:
            w.writerow([it.rank, it.frame_id, it.risk_score, it.action_tier.value, it.in_review_budget, it.cvat_deep_link, " | ".join(it.reasons_vn)])

    print("\n=== M13 MVP REVIEWER PRIORITIZATION QUEUE (10 ANH MAU) ===")
    print(f"{'Rank':<5} {'Frame':<26} {'Score':<7} {'Tier':<12} {'Top20%':<7} {'Ly do chinh'}")
    print("-" * 105)
    for it in queue:
        top_flag = "YES" if it.in_review_budget else "-"
        print(f"{it.rank:<5} {it.frame_id:<26} {it.risk_score:<7.1f} {it.action_tier.value:<12} {top_flag:<7} {it.reasons_vn[0]}")
    print("-" * 105)
    print(f"Da xuat file hang doi: {csv_path}")
    print("De mo giao dien Web soi anh 2 lop Xanh/Do, chay lenh:")
    print("  streamlit run src/m13/ui/app.py\n")


if __name__ == "__main__":
    main()
