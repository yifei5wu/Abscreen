from pathlib import Path

from abscreen.pipeline import AbscreenPipeline


def test_pipeline_scores_sample_fasta(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg = root / "configs" / "default.yaml"
    fasta = root / "examples" / "sample.fasta"

    pipe = AbscreenPipeline.from_yaml(str(cfg))
    rows = pipe.score_fasta(str(fasta))

    assert len(rows) == 3
    r0 = rows[0].as_dict()

    for key in [
        "sequence_id",
        "length",
        "hydrophobicity_score",
        "charge_score",
        "isoelectric_point",
        "aggregation_risk_score",
        "solubility_score",
        "abscreen_score",
        "confidence_score",
        "risk_flags",
        "reference",
    ]:
        assert key in r0

    assert r0["length"] == len(rows[0].sequence)
    assert 0.0 <= r0["abscreen_score"] <= 1.0
    assert 0.0 <= r0["confidence_score"] <= 1.0

    outdir = tmp_path / "out"
    outputs = pipe.export(rows, str(outdir))
    assert (outdir / "results.csv").exists()
    assert (outdir / "results.json").exists()
    assert (outdir / "report.md").exists()
    assert outputs["report"].endswith("report.md")


def test_golden_scores_regression():
    """Fails if model weights, features or dependencies change scores unexpectedly."""
    import json

    root = Path(__file__).resolve().parents[1]
    golden = json.loads((root / "tests" / "data" / "golden_scores.json").read_text())
    for mode, expected in golden.items():
        pipe = AbscreenPipeline.from_yaml(str(root / "configs" / "default.yaml"), mode=mode)
        for row in pipe.score_fasta(str(root / "examples" / "sample.fasta")):
            exp = expected[row.sequence_id]
            assert abs(row.abscreen_score - exp["abscreen_score"]) < 1e-4
            assert abs(row.aggregation_risk_score - exp["aggregation_risk_score"]) < 1e-4


def test_score_sequences_and_input_validation(tmp_path: Path):
    import pytest

    root = Path(__file__).resolve().parents[1]
    pipe = AbscreenPipeline.from_yaml(str(root / "configs" / "default.yaml"))
    rows = pipe.score_sequences(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"])
    assert rows[0].sequence_id == "seq_1"
    with pytest.raises(ValueError):
        pipe.score_sequences(["MKT"], ids=["a", "b"])
    empty = tmp_path / "empty.fasta"
    empty.write_text("")
    with pytest.raises(ValueError):
        pipe.score_fasta(str(empty))
