from src.ppe_rules import Detection, extract_violations, summarize_violations


VIOLATION_CLASSES = ["NO-Hardhat", "NO-Safety Vest", "NO-Mask"]


def test_no_detections_means_no_violations():
    assert extract_violations([], VIOLATION_CLASSES) == []


def test_compliant_detections_are_not_violations():
    detections = [
        Detection("Person", 0.95, (0, 0, 10, 10)),
        Detection("Hardhat", 0.90, (0, 0, 10, 10)),
        Detection("Safety Vest", 0.88, (0, 0, 10, 10)),
    ]
    assert extract_violations(detections, VIOLATION_CLASSES) == []


def test_missing_hardhat_is_flagged():
    detections = [
        Detection("Person", 0.95, (0, 0, 10, 10)),
        Detection("NO-Hardhat", 0.91, (1, 1, 9, 9)),
    ]
    violations = extract_violations(detections, VIOLATION_CLASSES)
    assert len(violations) == 1
    assert violations[0].class_name == "NO-Hardhat"


def test_multiple_violations_all_flagged():
    detections = [
        Detection("Person", 0.95, (0, 0, 10, 10)),
        Detection("NO-Hardhat", 0.91, (1, 1, 9, 9)),
        Detection("NO-Safety Vest", 0.87, (2, 2, 8, 8)),
    ]
    violations = extract_violations(detections, VIOLATION_CLASSES)
    class_names = {v.class_name for v in violations}
    assert class_names == {"NO-Hardhat", "NO-Safety Vest"}


def test_unknown_class_is_ignored():
    detections = [Detection("Truck", 0.99, (0, 0, 5, 5))]
    assert extract_violations(detections, VIOLATION_CLASSES) == []


def test_summarize_no_violations():
    assert summarize_violations([]) == "No violations detected"


def test_summarize_counts_by_class():
    detections = [
        Detection("NO-Hardhat", 0.9, (0, 0, 1, 1)),
        Detection("NO-Hardhat", 0.8, (0, 0, 1, 1)),
        Detection("NO-Safety Vest", 0.7, (0, 0, 1, 1)),
    ]
    violations = extract_violations(detections, VIOLATION_CLASSES)
    summary = summarize_violations(violations)
    assert "3 violation(s) detected" in summary
    assert "NO-Hardhat (x2)" in summary
    assert "NO-Safety Vest (x1)" in summary
