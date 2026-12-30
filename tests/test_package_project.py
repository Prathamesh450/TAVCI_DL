import json
import zipfile

import pytest

from scripts import package_project


def test_package_uses_allowlist_and_redacts_private_image_paths(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "configs").mkdir()
    (root / "data" / "images").mkdir(parents=True)
    (root / "assets" / "samples").mkdir(parents=True)
    (root / "results" / "smoke").mkdir(parents=True)
    (root / "AI_HANDOFF.md").write_text("handoff", encoding="utf-8")
    (root / "README.md").write_text("readme", encoding="utf-8")
    (root / "src" / "safe.py").write_text("x = 1", encoding="utf-8")
    (root / "configs" / "models.example.json").write_text("{}", encoding="utf-8")
    (root / "configs" / "models.json").write_text("private config", encoding="utf-8")
    (root / ".env.local").write_text("API_KEY=secret", encoding="utf-8")
    (root / "data" / "images" / "private.png").write_bytes(b"private image")
    (root / "assets" / "samples" / "private.png").write_bytes(b"private sample")
    (root / "results" / "smoke" / "private.png").write_bytes(b"private report image")
    local_path = "C:" + chr(92) + "Users" + chr(92) + "Example Person" + chr(92) + "Pictures" + chr(92) + "family.jpg"
    report = {"image": local_path, "input_image": {"sha256": "abc123", "path": local_path}}
    (root / "results" / "smoke" / "report.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(package_project, "ROOT", root)
    out = root / "export.zip"
    package_project.main(["--output", str(out)])
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert zf.testzip() is None
        assert any(n.endswith("/AI_HANDOFF.md") for n in names)
        assert any(n.endswith("/src/safe.py") for n in names)
        joined = "\n".join(names) + "\n" + "\n".join(zf.read(n).decode("utf-8", "ignore") for n in names)
        assert "models.json" not in joined and ".env.local" not in joined and "private.png" not in joined
        assert "C:" + chr(92) + "Users" + chr(92) + "Example Person" not in joined
        packaged = json.loads(zf.read(next(n for n in names if n.endswith("/report.json"))))
        assert packaged["input_image"]["path"] == "image:sha256:abc123"


def test_package_rejects_credentials_in_allowlisted_source(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "AI_HANDOFF.md").write_text("handoff", encoding="utf-8")
    token = "sk" + "-" + "123456789012345678901234"
    (root / "src" / "unsafe.py").write_text("token = " + repr(token), encoding="utf-8")
    monkeypatch.setattr(package_project, "ROOT", root)
    with pytest.raises(package_project.PackagingSecurityError):
        package_project.main(["--output", str(root / "out.zip")])
