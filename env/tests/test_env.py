import io
import json
from unittest.mock import patch
from urllib.error import URLError

from env.clinical_tools import ClinicalEnvSession, DEFAULT_NORMAL, load_alias_map, lookup_test
from env.reward import compute_score, tier1_exact_match, tier2_llm_judge

SAMPLE_OSCE = {
    "Objective_for_Doctor": "Evaluate a 35-year-old female with diplopia.",
    "Patient_Actor": {
        "Demographics": "35-year-old female",
        "History": "1-month history of double vision that worsens in the evening.",
    },
    "Physical_Examination_Findings": {
        "Vital_Signs": {"Temperature": "36.8°C", "Blood_Pressure": "120/80 mmHg"},
        "Neurological Examination": "Ptosis of right upper eyelid worsening on upward gaze.",
    },
    "Test_Results": {
        "Complete Blood Count": "WBC 7.2, Hb 13.4, Plt 240.",
        "Chest CT": {"Findings": "Normal, no thymoma detected."},
        "Pelvic Ultrasound": "Normal uterus and ovaries.",
    },
    "Correct_Diagnosis": "Myasthenia gravis",
}


def wrap_call(name: str, args) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


def fake_llm_response(text: str) -> io.BytesIO:
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8"))


# 1. Malformed model outputs and schema violations (must return -0.5, never crash)
def test_malformed_tool_calls_never_crash():
    broken_cases = [
        "",
        "I think the patient has Myasthenia gravis.",
        "<tool_call>{not valid json}</tool_call>",
        "<tool_call>{\"name\": \"submit_diagnosis\", \"arguments\": \"Myasthenia gravis\"}</tool_call>",
        wrap_call("submit_diagnosis", {"dx": "Myasthenia gravis"}),
        wrap_call("submit_diagnosis", {"diagnosis": "   "}),
    ]
    for traj in broken_cases:
        assert compute_score("clinical_triage", traj, "Myasthenia gravis") == -0.5


# 2. Partial corruption: valid final submission after a broken earlier turn still grades
def test_recovers_after_malformed_earlier_turn():
    traj = (
        "<tool_call>{truncated json</tool_call>\n"
        + wrap_call("submit_diagnosis", {"diagnosis": "Myasthenia gravis"})
    )
    assert compute_score("clinical_triage", traj, "Myasthenia gravis") == 1.25


# 3. Tier-1 grader traps: punctuation variants pass, distinct/opposite subtypes fail
def test_tier1_edge_cases():
    assert tier1_exact_match("Post traumatic stress disorder", "Post-traumatic stress disorder", [])
    assert tier1_exact_match("Alzheimers disease", "Alzheimer's disease", [])
    assert not tier1_exact_match("Hodgkin lymphoma", "Non-Hodgkin lymphoma", [])
    assert not tier1_exact_match("Type 1 diabetes", "Type 2 diabetes", [])
    assert not tier1_exact_match("Acute renal failure", "Chronic renal failure", [])
    assert not tier1_exact_match("Myasthenia", "Myasthenia gravis", [])


# 4. Turn-count clamping and multiple submissions (grades last submission)
def test_turn_clamping_and_multiple_submissions():
    ask = wrap_call("ask_patient", {"question": "Any weakness?"})
    over_limit = "\n".join([ask] * 12 + [wrap_call("submit_diagnosis", {"diagnosis": "Myasthenia gravis"})])
    assert compute_score("clinical_triage", over_limit, "Myasthenia gravis") == 1.0

    flip_to_wrong = (
        wrap_call("submit_diagnosis", {"diagnosis": "Myasthenia gravis"})
        + "\n"
        + wrap_call("submit_diagnosis", {"diagnosis": "Stroke"})
    )
    assert compute_score("clinical_triage", flip_to_wrong, "Myasthenia gravis") == 0.0


# 5. Tier-2 LLM judge: network failure must fail closed (0.0), not crash training
def test_tier2_judge_failure_and_parsing(monkeypatch):
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    assert tier2_llm_judge("MG", "Myasthenia gravis", []) is False

    monkeypatch.setenv("JUDGE_BASE_URL", "http://127.0.0.1:8001/v1")
    with patch("env.reward.request.urlopen", side_effect=URLError("connection refused")):
        assert tier2_llm_judge("MG", "Myasthenia gravis", []) is False

    with patch("env.reward.request.urlopen", return_value=fake_llm_response("YES")):
        assert tier2_llm_judge("Ocular myasthenia", "Myasthenia gravis", []) is True


# 6. Exact catalog matching blocks substring false positives
def test_exact_catalog_blocks_substring_traps():
    alias_map = load_alias_map()
    res, hit = lookup_test("  cbc  ", SAMPLE_OSCE, alias_map)
    assert hit and "WBC 7.2" in res

    res, hit = lookup_test("Chest CT", SAMPLE_OSCE, alias_map)
    assert hit and "no thymoma" in res

    for bad_query in ["a", "ultrasound", "Abdominal Ultrasound", "exam"]:
        res, hit = lookup_test(bad_query, SAMPLE_OSCE, alias_map)
        assert not hit and res == DEFAULT_NORMAL


# 7. Hybrid session: catalog hit skips LLM, miss invokes Measurement Agent & tracks stats
def test_hybrid_lookup_and_stats_tracking(monkeypatch):
    monkeypatch.setenv("PATIENT_BASE_URL", "http://127.0.0.1:8001/v1")
    session = ClinicalEnvSession(json.dumps(SAMPLE_OSCE))

    with patch("env.clinical_tools.request.urlopen") as mock_open:
        obs, done = session.execute("order_test", {"test_name": "CBC"})
        assert "WBC 7.2" in obs and not done
        mock_open.assert_not_called()

    with patch("env.clinical_tools.request.urlopen", return_value=fake_llm_response("Normal, no thymoma detected.")):
        obs, done = session.execute("order_test", {"test_name": "CT thorax with contrast"})
        assert "no thymoma" in obs and not done

    with patch("env.clinical_tools.request.urlopen", side_effect=URLError("timeout")):
        obs, done = session.execute("order_test", {"test_name": "Sweat chloride test"})
        assert obs == DEFAULT_NORMAL and not done

    assert session.stats["catalog_hits"] == 1
    assert session.stats["catalog_misses"] == 2
    assert session.stats["llm_fallback_calls"] == 2
    assert session.stats["llm_fallback_errors"] == 1
    assert session.stats["llm_fallback_time_s"] >= 0.0


# 8. Zero leakage: Patient server sees no diagnosis/labs/exams; Measurement server sees no diagnosis/history
def test_zero_leakage_across_both_servers(monkeypatch):
    monkeypatch.setenv("PATIENT_BASE_URL", "http://127.0.0.1:8001/v1")
    captured = {}

    def fake_urlopen(req, timeout=20):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return fake_llm_response("OK")

    session = ClinicalEnvSession(SAMPLE_OSCE)
    with patch("env.clinical_tools.request.urlopen", side_effect=fake_urlopen):
        session.execute("ask_patient", {"question": "When is it worse?"})
    patient_payload = json.dumps(captured["body"]).lower()
    assert "myasthenia" not in patient_payload
    assert "wbc 7.2" not in patient_payload
    assert "ptosis" not in patient_payload

    with patch("env.clinical_tools.request.urlopen", side_effect=fake_urlopen):
        session.execute("order_test", {"test_name": "AChR antibody panel"})
    measurement_payload = json.dumps(captured["body"]).lower()
    assert "myasthenia" not in measurement_payload
    assert "double vision" not in measurement_payload