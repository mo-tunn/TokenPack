"""TokenPack teslim arsivi olusturucu.

Kullanim:
    python thesis/build_archive.py

Uretir:
    dist/TokenPack_Tez_Teslim.zip   (tez + sunum + kanit ozetleri, kucuk)
    dist/TokenPack_Kanit_180case.zip (180-case sonuc klasoru, ~173 MB)

Buyuk `frozen_pipeline/` (~3 GB) bu betige dahil edilmez; harici disk
kopyasi icin archive/README.md icindeki komut kullanilir.
"""

from __future__ import annotations

import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"

DELIVERY_FILES = [
    "thesis/TokenPack_Tez_Final.md",
    "thesis/TokenPack_Tez_Final.docx",
    "thesis/TokenPack_Tez_Final.pdf",
    "thesis/build_thesis_docx.py",
    "thesis/build_presentation.py",
    "presentation/TokenPack_Sunum.pptx",
    "presentation/TokenPack_Sunum.pdf",
    "docs/closure/2026-12-02-thesis-kapanis-notu.md",
    "docs/audit/2026-09-16-inceleme-ve-iyilestirme-plani.md",
    "README.md",
    "submission/paper/main.tex",
    "submission/paper/main.bbl",
    "submission/paper/main.pdf",
    "submission/paper/references.bib",
    "submission/results/longbench_v2_a100_180_20261021/PHASE47_LONGBENCH_180_ANALYSIS.md",
    "submission/results/longbench_v2_a100_180_20261021/PHASE47_LONGBENCH_180_ANALYSIS.json"
    if (ROOT / "submission/results/longbench_v2_a100_180_20261021/PHASE47_LONGBENCH_180_ANALYSIS.json").exists()
    else "submission/results/longbench_v2_a100_180_20261021/phase47_longbench_180_analysis.json",
    "submission/results/longbench_v2_a100_180_20261021/task_report.json",
    "submission/results/longbench_v2_a100_180_20261021/phase47_longbench_180_case_level.csv",
    "submission/results/longbench_v2_a100_180_20261021/phase47_longbench_180_subgroups.csv",
    "submission/results/metric_v2/canonical/readout.md",
    "longbench_subset36_results_142519/evaluation.md",
    "frozen_pipeline/reports/PHASE28_REPORT_TR.md",
]

TABLE_DIR = ROOT / "submission/paper/tables"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect() -> list[Path]:
    files = []
    for rel in DELIVERY_FILES:
        path = ROOT / rel
        if path.exists():
            files.append(path)
        else:
            print(f"uyari: bulunamadi -> {rel}")
    if TABLE_DIR.exists():
        files.extend(sorted(TABLE_DIR.glob("*.tex")))
    return files


def build_manifest(files: list[Path]) -> str:
    lines = [
        "# TokenPack Tez Teslim Arsivi",
        "",
        f"Olusturma: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Dosya sayisi: {len(files)}",
        "",
        "| Dosya | Boyut (KB) | SHA-256 |",
        "|---|---:|---|",
    ]
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"| `{rel}` | {path.stat().st_size / 1024:.1f} | `{sha256(path)[:32]}…` |")
    lines += [
        "",
        "## Tez metni",
        "",
        "- `thesis/TokenPack_Tez_Final.md` — kaynak Markdown.",
        "- `thesis/TokenPack_Tez_Final.docx` — Word teslim kopyasi (icerik tablosu guncel).",
        "- `thesis/TokenPack_Tez_Final.pdf` — PDF teslim kopyasi.",
        "",
        "## Sunum",
        "",
        "- `presentation/TokenPack_Sunum.pptx` — 21 slayt, 16:9.",
        "- `presentation/TokenPack_Sunum.pdf` — PDF yedek.",
        "",
        "## Yeniden uretim",
        "",
        "```bash",
        "python thesis/build_thesis_docx.py",
        "python thesis/build_presentation.py",
        "python thesis/build_archive.py",
        "```",
        "",
        "DOCX icerik tablosu ve PDF, Word/PowerPoint ile guncellenmistir.",
    ]
    return "\n".join(lines) + "\n"


def write_zip(target: Path, files: list[Path], extra: dict[str, str] | None = None):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        for name, text in (extra or {}).items():
            archive.writestr(name, text)
    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"yazildi: {target.relative_to(ROOT)}  ({size_mb:.1f} MB, {len(files)} dosya)")


def main():
    DIST.mkdir(exist_ok=True)
    files = collect()
    manifest = build_manifest(files)
    (DIST / "MANIFEST.md").write_text(manifest, encoding="utf-8")

    write_zip(
        DIST / "TokenPack_Tez_Teslim.zip",
        files,
        {"MANIFEST.md": manifest},
    )

    evidence_dir = ROOT / "submission/results/longbench_v2_a100_180_20261021"
    if evidence_dir.exists():
        evidence_files = [p for p in evidence_dir.rglob("*") if p.is_file()]
        write_zip(
            DIST / "TokenPack_Kanit_180case.zip",
            evidence_files,
            {
                "README.md": (
                    "# LongBench-v2 180-case kanit arsivi\n\n"
                    "Bu arsiv, tezin birincil uctan uca kanitini olusturan 180-case\n"
                    "sonuc klasorunu icerir. Ozet okuma icin PHASE47_LONGBENCH_180_ANALYSIS.md\n"
                    "dosyasindan baslayin.\n"
                )
            },
        )


if __name__ == "__main__":
    main()
