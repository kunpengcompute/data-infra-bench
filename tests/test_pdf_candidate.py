import pytest

from runner import two_layer_pdf as pdf


def test_pdf_content_identity_detects_same_size_replacement_and_is_path_independent(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"AAAA")
    rows = [{"source_id": "a", "file_path": str(path)}]
    before = pdf.pdf_content_identity(rows)
    path.write_bytes(b"BBBB")
    assert pdf.pdf_content_identity(rows)["sha256"] != before["sha256"]
    other = tmp_path / "copy.pdf"
    other.write_bytes(b"BBBB")
    assert pdf.pdf_content_identity([{**rows[0], "file_path": str(other)}]) == pdf.pdf_content_identity(rows)
    with pytest.raises(ValueError, match="duplicate"):
        pdf.pdf_content_identity(rows * 2)


def test_batched_six_table_output_matches_legacy_and_reports_failures(tmp_path):
    import lance
    from reportlab.pdfgen import canvas

    source = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(source))
    c.drawString(72, 720, "PDF bounded output candidate.")
    c.save()
    rows = [{"source_id": f"doc{i}", "file_path": str(source)} for i in range(3)]
    rows.append({"source_id": "missing", "file_path": str(tmp_path / "absent.pdf")})
    kwargs = {"embedder": lambda text: [0.5] * 384, "enable_ocr": False}
    legacy = pdf.run_two_layer_pdf(rows, str(tmp_path / "legacy"), **kwargs)
    bounded = pdf.run_two_layer_pdf(rows, str(tmp_path / "bounded"), document_batch_size=1, **kwargs)
    assert bounded["n_documents"] == 4
    assert bounded["candidate"]["batches"] == 4
    assert bounded["failure_breakdown"]["file_missing"] == 1
    assert bounded["document_status_breakdown"] == legacy["document_status_breakdown"]
    assert len(bounded["lance_outputs"]) == 6
    for table in legacy["lance_outputs"]:
        old = lance.dataset(legacy["lance_outputs"][table]).to_table().to_pylist()
        new = lance.dataset(bounded["lance_outputs"][table]).to_table().to_pylist()
        assert old == new
    assert bounded["candidate"]["max_batch_output_rows"] < sum(
        lance.dataset(p).count_rows() for p in legacy["lance_outputs"].values())


def test_pdf_bind_content_is_opt_in_and_batch_size_validated(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a PDF")
    rows = [{"source_id": "broken", "file_path": str(path)}]
    result = pdf.run_two_layer_pdf(rows, str(tmp_path / "out"), bind_content=True, enable_ocr=False)
    assert result["run_result"]["fingerprints"]["input_fingerprint"] == pdf.pdf_content_identity(rows)["sha256"]
    assert result["n_failures"] > 0
    with pytest.raises(ValueError):
        pdf.run_two_layer_pdf(rows, str(tmp_path / "bad"), document_batch_size=0)


def test_legacy_elapsed_still_includes_manifest_iteration(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(pdf.time, "time", lambda: clock[0])

    def rows():
        clock[0] += 5
        yield {"source_id": "missing", "file_path": str(tmp_path / "absent.pdf")}

    result = pdf.run_two_layer_pdf(rows(), str(tmp_path / "out"), enable_ocr=False)
    assert result["total_e2e_s"] == 5.0
