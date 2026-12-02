# TokenPack Arşivleme Rehberi

Bu klasör, tez tesliminden sonra projenin **okunabilir, taşınabilir ve yeniden
üretilebilir** kalması için hangi dosyanın nereye gittiğini tanımlar.

## 1. Teslim paketi (küçük, ~1.5 MB)

`dist/TokenPack_Tez_Teslim.zip`

İçerik:

- `thesis/TokenPack_Tez_Final.md` — tez kaynağı (Markdown).
- `thesis/TokenPack_Tez_Final.docx` — Word teslim kopyası; içindekiler tablosu güncel.
- `thesis/TokenPack_Tez_Final.pdf` — 46 sayfa, PDF teslim kopyası.
- `presentation/TokenPack_Sunum.pptx` — 21 slayt, 16:9 savunma sunumu.
- `presentation/TokenPack_Sunum.pdf` — sunum PDF yedeği.
- `docs/closure/2026-12-02-thesis-kapanis-notu.md` — nihai iddia/sınır notu.
- `docs/audit/2026-09-16-inceleme-ve-iyilestirme-plani.md` — denetim kaydı.
- `README.md`, `submission/paper/*` — makale kaynağı ve tabloları.
- Kanıt özetleri: 180-case analiz MD/JSON/CSV, `task_report.json`,
  metric-v2 readout, 36-case evaluation, frozen pipeline raporu.
- `MANIFEST.md` — dosya listesi, boyut ve SHA-256 özetleri.

Bu paket e-posta veya bulut ile taşınabilir; tüm sayılar tezdeki tablolarla
eşleşir.

## 2. Birincil kanıt arşivi (~50 MB sıkıştırılmış)

`dist/TokenPack_Kanit_180case.zip`

`submission/results/longbench_v2_a100_180_20261021/` klasörünün tamamı:
254 dosya, açılmış hâlde ~173 MB. `longbench_generation_tasks.jsonl` (70 MB)
ve `selected_cases.jsonl` (33 MB) bu boyutun büyük kısmıdır.

Okumaya `PHASE47_LONGBENCH_180_ANALYSIS.md` ile başlayın.

## 3. Harici disk kopyası (tam kanıt, ~3 GB)

`frozen_pipeline/` (~3.05 GB) ve ham deney çıktıları depo içinde tutulur ama
sürüm kontrolüne ve küçük arşive dahil edilmez. Harici diske kopyalamak için:

```powershell
$dst = "E:\TokenPack-Arsiv"
New-Item -ItemType Directory -Force -Path $dst | Out-Null

robocopy "frozen_pipeline" "$dst\frozen_pipeline" /MIR /R:1 /W:1 /NFL /NDL /NP
robocopy "submission\results\longbench_v2_a100_180_20261021" `
         "$dst\longbench_v2_a100_180_20261021" /MIR /R:1 /W:1 /NFL /NDL /NP
robocopy "longbench_subset36_results_142519" `
         "$dst\longbench_subset36_results_142519" /MIR /R:1 /W:1 /NFL /NDL /NP

Copy-Item "dist\TokenPack_Tez_Teslim.zip", "dist\TokenPack_Kanit_180case.zip" $dst
```

Kopyalama sonrası doğrulama:

```powershell
Get-FileHash "$dst\TokenPack_Tez_Teslim.zip" -Algorithm SHA256
Get-FileHash "dist\TokenPack_Tez_Teslim.zip" -Algorithm SHA256
```

İki hash aynı olmalıdır.

## 4. Kodun dondurulmuş sürümü

- Kod etiketi: `thesis-final`
- Kod commit'i: `0a8dfc4`
- Teslim etiketi: `thesis-delivery` (tez, sunum ve arşiv belgelerini içerir)
- Test durumu: `python -m pytest -q` → 260 passed.

Kodu geri almak için:

```bash
git clone https://github.com/mo-tunn/TokenPack.git
cd TokenPack
git checkout thesis-final       # dondurulmuş kod
git checkout thesis-delivery    # kod + tez + sunum
```

## 5. Yeniden üretim

```bash
python thesis/build_thesis_docx.py     # Markdown -> DOCX
python thesis/build_presentation.py    # PPTX sunum
python thesis/build_archive.py         # dist/ zip paketleri
```

DOCX içindekiler tablosu ve PDF çıktısı Word ile, sunum PDF'i PowerPoint ile
güncellenmiştir. Word/PowerPoint yoksa DOCX açıldığında tablo için `F9`
yeterlidir.

## 6. Neyin arşivlenmediği

- `.test-tmp/`, `__pycache__/`, `.pytest_cache/` — geçici test çıktıları.
- `dist/` — bu rehberin ürettiği arşivler (git'te izlenmez).
- `submission/data/` — büyük ham veri kümeleri; kamuya açık kaynaktan yeniden indirilebilir.
- Model ağırlıkları ve GPU/Modal/Kaggle çalışma dizinleri.
