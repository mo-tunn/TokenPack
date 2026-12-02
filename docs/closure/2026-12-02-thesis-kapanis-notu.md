# TokenPack Tez Kapanış Notu

**Tarih:** 2026-12-02  
**Durum:** Kod donduruldu. Yeni deney, yeni GPU/Modal/Kaggle koşusu ve yeni araştırma hattı yok.  
**Teslim durumu:** `main` üzerinde `thesis-final` etiketi; tüm testler geçiyor (260 passed).

Bu not, tez teslimi ve sunum sırasında "hangi sayı nereden geliyor, ne iddia ediyoruz, neyi iddia etmiyoruz" sorularına tek referans olması için yazıldı.

## 1. Nihai teknik durum

- MCP varsayılan profili `production`: 250/40/320 chunk, kaynak sırası, aday havuzu 250.
- Tez/demo profili `paper-180`: 650/120/900 chunk, skor sırası, aday havuzu 300. Bu profil 180-case çalışmasının çözümlenmiş konfigürasyonuyla eşleşir.
- Algoritmik varsayılanlar korundu: `structure-aware` chunking, `evidence-hybrid` scoring, `budget-top-k` selector, `budget_ratio=0.50`, `compress="none"`.
- XGB, knapsack veya LLMLingua varsayılan yapılmadı.
- MCP çıktı yolu artık workspace dışına taşmıyor; workspace kökü için çıktı `.tokenpack/out/` altına yazılıyor.
- MCP cevabı varsayılan olarak kompakt: yollar, profil ve token metrikleri dönüyor; tam metin `read_packed_context` ile okunuyor.
- `rendered_context_tokens` ve `estimated_prompt_tokens` metadata'da raporlanıyor.

## 2. Nihai kanıt özeti

| Kanıt | Ölçek | Sonuç | Tezdeki rolü |
|---|---:|---|---|
| LongBench-v2 180-case | 180 soru, 3 yöntem | Full 74/180, production RAG 60/180, TokenPack 72/180; TokenPack context tasarrufu %44.35 | Birincil uçtan uca kanıt |
| 180-case paired test | 180 eşleşmiş soru | TokenPack vs RAG: +6.67 pp, Holm p=0.0869; TokenPack vs full: -1.11 pp, p=0.8714 | "Suggestive, confirmatory değil" |
| LongBench metric-v2 | 83 soru (tümü short) | Full 32/83, production RAG 34/83, TokenPack 37/83 | Tarihsel/exploratory destek |
| LongBench subset36 XGB | 36 soru | A 20/36, B 18/36, C 18/36; B vs C sıfır discordant | Negatif sonuç: XGB avantajı yok |
| QASPER compression | 200 soru / 77 paper | TokenPack ~%51.1 tasarruf, 0.934 lexical coverage; LLMLingua-2 ~%50.6 tasarruf, 0.713 coverage | Evidence-retention kanıtı |

### 180-case ayrıntıları

- Yöntemler: `full-context`, `production-rag-50`, `tokenpack-50`.
- TokenPack ortalama context: 24,333.7 token; full-context: 43,727.2 token.
- Aggregate context tasarrufu: %44.35; aggregate prompt tasarrufu: %42.59.
- TokenPack vs production RAG: 19 TokenPack-only doğru, 7 RAG-only doğru; fark +6.67 pp.
- Holm düzeltmesi sonrası p=0.0869 olduğu için bu fark **istatistiksel olarak kanıtlanmış üstünlük değildir**.
- TokenPack vs full-context: -1.11 pp, p=0.8714. Bu, eşdeğerlik veya non-inferiority kanıtı değildir; non-inferiority marjı önceden tanımlanmadı.

## 3. Nihai iddia

TokenPack, bu tez kapsamındaki 180-case örneklemde full-context'e yakın nokta tahmini doğruluğu korurken context token'larında yaklaşık %44 tasarruf sağlar. Production RAG'a göre gözlenen +6.67 pp fark umut vericidir ancak Holm düzeltmesi sonrası anlamlı değildir. Bu nedenle tez, **verimlilik + parity** iddiasını savunur; istatistiksel üstünlük iddia etmez.

## 4. İddia edilmeyenler

- LongBench-v2'nin tamamında (503 soru) performans.
- Full-context veya production RAG'a karşı istatistiksel üstünlük.
- XGB, knapsack veya LLMLingua'nın varsayılan olarak daha iyi olduğu.
- Uçtan uca gecikme (latency) avantajı.
- İnsan değerlendirmesiyle doğrulanmış cevap kalitesi.
- QASPER lexical coverage'ın insan-judged answer quality yerine geçtiği.

## 5. Sınırlılıklar

- 180-case örneklem 8k-100k cl100k context aralığına ve official short/medium etiketlerine sınırlıdır; official long cases dışlanmıştır.
- Alt grup analizleri küçük ve descriptive'dir; confirmatory değildir.
- 83-case metric-v2 tarihsel ve exploratory'dir; tüm case'ler short'tur.
- 36-case XGB sonucu dengeli bir subset'tir; resmi 503-case sonucu değildir.
- Latency ölçümleri shard/batch ortalamasıdır; per-request veya end-to-end değildir.
- QASPER sonuçları lexical evidence coverage proxy'sidir.

## 6. Demo

MCP üzerinden tez profili:

```json
{
  "source": ".",
  "query": "What evidence supports the main claim?",
  "profile": "paper-180"
}
```

Dönen `output_path` ile tam içerik dilimlenerek okunur:

```json
{
  "path": "<output_path>",
  "offset": 0,
  "max_chars": 20000
}
```

Varsayılan `production` profili günlük kullanım içindir. `paper-180` yalnızca 180-case konfigürasyonunu birebir tekrarlamak için seçilmelidir.

## 7. Kanıt dosyaları

- `submission/results/longbench_v2_a100_180_20261021/PHASE47_LONGBENCH_180_ANALYSIS.md`
- `submission/results/longbench_v2_a100_180_20261021/task_report.json`
- `submission/results/metric_v2/canonical/readout.md`
- `longbench_subset36_results_142519/evaluation.md`
- `frozen_pipeline/reports/PHASE28_REPORT_TR.md`
- `docs/audit/2026-09-16-inceleme-ve-iyilestirme-plani.md`

Bu dosyaların bir kısmı git dışında tutulmaktadır (özellikle `frozen_pipeline` ve 180-case çıktıları). Silinmemeli; teslim/arsiv için ayrıca yedeklenmelidir.

## 8. Bilinçli olarak yapılmayanlar

- Yeni GPU/Modal/Kaggle deneyi.
- Varsayılan algoritma veya scoring ağırlıklarının değiştirilmesi.
- XGB/knapsack/LLMLingua'nın varsayılan yapılması.
- Büyük deney çıktılarının git'e eklenmesi.
- Sonuçları yeniden üretmek için yeni bir benchmark koşusu.

## 9. Kapanış

Kod tarafında yapılacak iş kalmadı. Bundan sonraki adım yalnızca tez yazımı, sunum ve arşivlemedir. Yeni bir kod değişikliği gerekirse bu not ve `thesis-final` etiketi referans alınmalı; yeni deney başlatılmamalıdır.
