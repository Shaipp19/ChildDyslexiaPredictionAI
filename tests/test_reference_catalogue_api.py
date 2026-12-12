"""API tests for draft, verified, and active reference catalogues."""

from io import BytesIO

import pymupdf as fitz
from fastapi.testclient import TestClient

from childhandwritingai.api import app as app_module
from childhandwritingai.core.config import settings
from childhandwritingai.main import app

client = TestClient(app)


def _pdf(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page(width=400, height=300)
    page.insert_text((60, 80), text)
    content = document.tobytes()
    document.close()
    return content


def _use_temp_storage(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "reference_documents_dir", tmp_path / "references")
    monkeypatch.setattr(settings, "reference_catalogues_dir", tmp_path / "catalogues")
    monkeypatch.setattr(settings, "documents_dir", tmp_path / "documents")


def test_reference_catalogue_requires_review_before_activation(
    tmp_path, monkeypatch
) -> None:
    """Extracted prompts remain a draft until a reviewer verifies the catalogue."""
    _use_temp_storage(tmp_path, monkeypatch)
    pdf_content = _pdf("Copy the word apple.")
    response = client.post(
        "/references/upload",
        data={"reference_key": "kadysnet-booklet"},
        files={"file": ("blank-booklet.pdf", pdf_content, "application/pdf")},
    )

    assert response.status_code == 201
    draft = response.json()
    assert draft["version"] == 1
    assert draft["status"] == "draft"
    assert draft["verification_status"] == "pending"
    assert any("apple" in prompt["expected_text"] for prompt in draft["prompts"])
    assert all(prompt["answer_region"] is None for prompt in draft["prompts"])
    original_response = client.get(draft["original_file_url"])
    assert original_response.status_code == 200
    assert original_response.content == pdf_content

    denied = client.post(f"/references/{draft['reference_id']}/activate")
    assert denied.status_code == 409

    verification = client.post(
        f"/references/{draft['reference_id']}/verify",
        json={"reviewer_id": "researcher-01", "approved": True},
    )
    assert verification.status_code == 200
    assert verification.json()["verification_status"] == "verified"

    activated = client.post(f"/references/{draft['reference_id']}/activate")
    assert activated.status_code == 200
    assert activated.json()["status"] == "active"
    assert client.get("/references/active").json()["reference_id"] == draft["reference_id"]
    assert client.post(
        f"/references/{draft['reference_id']}/verify",
        json={"reviewer_id": "researcher-01", "approved": True},
    ).status_code == 409

    matched = client.post(
        "/documents/upload",
        files={
            "file": (
                "assessment-page.pdf",
                _pdf("Copy the word apple."),
                "application/pdf",
            )
        },
    )
    assert matched.status_code == 201
    matched_page = matched.json()["pages"][0]
    assert matched.json()["input_type"] == "assessment_pdf"
    assert matched_page["prompt_id"] == draft["prompts"][0]["prompt_id"]
    assert matched_page["reference_text"] == "Copy the word apple."

    unmatched = client.post(
        "/documents/upload",
        files={
            "file": (
                "general-page.pdf",
                _pdf("A completely unrelated note."),
                "application/pdf",
            )
        },
    )
    assert unmatched.status_code == 201
    unmatched_document = unmatched.json()
    assert unmatched_document["input_type"] == "general_pdf"
    assert unmatched_document["reference_match_status"] == "unmatched"
    assert unmatched_document["pages"][0]["prompt_id"] is None


def test_reference_catalogue_uses_ocr_fallback_for_scanned_master(
    tmp_path, monkeypatch
) -> None:
    """A scanned reference uses the configured OCR adapter and remains a draft."""
    _use_temp_storage(tmp_path, monkeypatch)
    document = fitz.open()
    page = document.new_page(width=400, height=300)
    image = BytesIO()
    from PIL import Image, ImageDraw

    scan = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(scan).text((60, 80), "Write apple", fill="black")
    scan.save(image, format="PNG")
    page.insert_image(page.rect, stream=image.getvalue())
    pdf_bytes = document.tobytes()
    document.close()
    monkeypatch.setattr(
        app_module.references,
        "recognize_printed_reference_page",
        lambda page_image: "Write apple",
    )

    response = client.post(
        "/references/upload",
        data={"reference_key": "kadysnet-booklet"},
        files={"file": ("scan.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    draft = response.json()
    assert draft["prompts"]
    assert draft["source_pages"][0]["text_source"] == "ocr"
    assert draft["verification_status"] == "pending"


def test_catalogue_edits_clear_previous_verification(
    tmp_path, monkeypatch
) -> None:
    """Any change to prompt data requires a new reviewer verification."""
    _use_temp_storage(tmp_path, monkeypatch)
    uploaded = client.post(
        "/references/upload",
        data={"reference_key": "edited-booklet"},
        files={"file": ("booklet.pdf", _pdf("Copy the word apple."), "application/pdf")},
    )
    reference = uploaded.json()
    reference_id = reference["reference_id"]
    approved = client.post(
        f"/references/{reference_id}/verify",
        json={"reviewer_id": "reviewer-02", "approved": True},
    )
    assert approved.status_code == 200

    prompt = reference["prompts"][0]
    edited = client.put(
        f"/references/{reference_id}/catalogue",
        json={
            "prompts": [
                {
                    "prompt_id": prompt["prompt_id"],
                    "page_number": prompt["page_number"],
                    "task_type": prompt["task_type"],
                    "expected_text": "Copy the word grapes.",
                    "prompt_sequence": prompt["prompt_sequence"],
                    "answer_region": None,
                }
            ]
        },
    )

    assert edited.status_code == 200
    assert edited.json()["verification_status"] == "pending"
    assert client.post(f"/references/{reference_id}/activate").status_code == 409
