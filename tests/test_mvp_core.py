import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m13.ai_signal.matcher import evaluate_ai_signal
from m13.contracts.config_loader import load_ontology, load_rules
from m13.contracts.schemas import ActionTier, ViolationCode
from m13.demo_data import generate_mvp_sample_dataset
from m13.rules_signal.engine import (
    evaluate_rule_signal,
    evaluate_visibility_signal,
    fuse_and_rank_batch,
)


def _run_all():
    rules = load_rules(ROOT / "config" / "rules.yaml")
    ontology = load_ontology(ROOT / "config" / "ontology_coco_bdd100k.yaml")
    frames, ai_cache = generate_mvp_sample_dataset(ROOT / "data" / "fixtures")
    scored = []
    for fr in frames:
        v = (
            evaluate_ai_signal(fr, ai_cache.get(fr.frame_id, []), rules, ontology)
            + evaluate_rule_signal(fr, rules)
            + evaluate_visibility_signal(fr, rules)
        )
        scored.append((fr, v))
    queue = fuse_and_rank_batch("test_run", scored, rules, budget_pct=20.0)
    return {it.frame_id: it for it in queue}, queue


def test_top_20_captures_critical_defects():
    by_id, queue = _run_all()
    top2 = [it.frame_id for it in queue if it.in_review_budget]
    assert len(top2) == 2
    assert set(top2) == {"G06_B023.jpg", "G06_S051.jpg"}
    assert by_id["G06_B023.jpg"].action_tier == ActionTier.MUST_FIX
    assert by_id["G06_S051.jpg"].action_tier == ActionTier.MUST_FIX


def test_p008_occlusion_and_missing_pedestrian():
    by_id, _ = _run_all()
    codes = {v.code for v in by_id["G06_B023.jpg"].violations}
    assert ViolationCode.AI_MISSING_OBJECT in codes
    assert ViolationCode.RULE_OCCLUSION_MISSING in codes


def test_p010_schema_contamination_and_wrong_class():
    by_id, _ = _run_all()
    codes = {v.code for v in by_id["G06_S051.jpg"].violations}
    assert ViolationCode.RULE_SCHEMA_INVALID in codes
    assert ViolationCode.AI_WRONG_CLASS in codes


def test_p012_invalid_geometry_and_extra_box():
    by_id, _ = _run_all()
    codes = {v.code for v in by_id["G06_B044.jpg"].violations}
    assert ViolationCode.RULE_GEOMETRY_INVALID in codes
    assert ViolationCode.AI_EXTRA_BOX in codes


def test_false_alarm_guards_traffic_sign_rider_and_clean_night():
    by_id, _ = _run_all()
    # Traffic sign & rider <-> person must NOT trigger false alarms
    sign_rider = by_id["G06_SIGN_RIDER_CLEAN.jpg"]
    assert sign_rider.risk_score == 0.0
    assert sign_rider.action_tier == ActionTier.AUTO_PASS

    # Clean dark night image must remain AUTO_PASS (Night-Scene Noise Guard)
    night_clean = by_id["G06_NIGHT_CLEAN.jpg"]
    assert night_clean.action_tier == ActionTier.AUTO_PASS
    assert night_clean.risk_score <= 10.0
