"""Communication summary spans must not hide located compute fusion candidates."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opportunities import identify, compatible_operand


def write_profile(path, unlocated_core, unlocated_name):
    header = ["Step Id", "Name", "Type", "Duration(us)", "Accelerator Core",
              "Input Shapes", "Input Data Types", "Output Shapes", "Output Data Types",
              "Start Time(us)", "Stream ID"]
    rows = [[10, "aclnnMuls", "Muls", 4, "AI_VECTOR_CORE", "128,1152", "DT_BF16",
             "128,1152", "DT_BF16", 100, 17],
            [10, "aclnnSigmoid", "Sigmoid", 4, "AI_VECTOR_CORE", "128,1152", "DT_BF16",
             "128,1152", "DT_BF16", 104.1, 17],
            [10, unlocated_name, "unknown", 40, unlocated_core,
             "", "", "", "", 90, "N/A"],
            # A different scheduler phase must not enter this result.
            [11, "aclnnMuls", "Muls", 4, "AI_VECTOR_CORE", "128,1152", "DT_BF16",
             "128,1152", "DT_BF16", 200, 17]]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream);writer.writerow(header);writer.writerows(rows)


def test_communication_summary_keeps_advisory_fusion(tmp_path):
    table = tmp_path / "kernel_details.csv"
    write_profile(table, "COMMUNICATION", "hcom_allReduce_AicpuKernel_1")
    result = identify(table, [10], threshold=0)
    assert not result["fusion_scan_complete"]
    assert result["located_compute_fusion_scanned"]
    assert result["unlocated_communication_summaries"] == 1
    candidate, = result["vector_fusion"]
    assert candidate["names"] == ["aclnnMuls", "aclnnSigmoid"]
    assert candidate["status"] == "NEEDS_DATAFLOW_REVIEW"
    assert candidate["occurrences"] == 1


def test_unlocated_compute_still_blocks_adjacency(tmp_path):
    table = tmp_path / "kernel_details.csv"
    write_profile(table, "AI_VECTOR_CORE", "unknown_compute")
    result = identify(table, [10], threshold=0)
    assert not result["located_compute_fusion_scanned"]
    assert result["vector_fusion"] == []


def test_flattened_binary_operand_is_only_a_hint(tmp_path):
    producer = {"output_shape": '"128,1152"', "output_dtype": "DT_BF16"}
    consumer = {"shape": '"147456;147456"', "dtype": "DT_BF16;DT_BF16"}
    link = compatible_operand(producer, consumer)
    assert link["kind"] == "flattened_same_numel"
    assert not link["dependency_proven"]
    assert compatible_operand(producer, dict(consumer, dtype="FLOAT;FLOAT")) is None
    assert compatible_operand(producer, dict(consumer, shape='"147455;147455"')) is None


def test_epoch_timestamp_preserves_positive_small_gap(tmp_path):
    table = tmp_path / "kernel_details.csv"
    write_profile(table, "COMMUNICATION", "hcom_allReduce_AicpuKernel_1")
    with table.open() as stream:
        reader = csv.DictReader(stream);fields = reader.fieldnames;rows = list(reader)
    rows[0].update({"Start Time(us)": "1796224873829519.667", "Duration(us)": "4.033"})
    rows[1]["Start Time(us)"] = "1796224873829523.722"
    # True gap is +0.022 us; binary float subtraction yields -0.033 us.
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    result = identify(table,[10],threshold=0)
    candidate, = result["vector_fusion"]
    assert candidate["names"] == ["aclnnMuls", "aclnnSigmoid"]
