# T.C.

# MANİSA CELAL BAYAR ÜNİVERSİTESİ

# HASAN FERDİ TURGUTLU TEKNOLOJİ FAKÜLTESİ

# YAZILIM MÜHENDİSLİĞİ BÖLÜMÜ

# TOKENPACK: 0/1 SIRT ÇANTASI PROBLEMİ İLE LLM BAĞLAM PENCERESİ SEÇİMİ

**LİSANS BİTİRME TEZİ**

**Metehan KIZILCIK**

**232803055**

**Danışman**

**Ersin ASLAN**

**MANİSA-2026**

[[PAGEBREAK]]

# TEZ ONAYI

Metehan KIZILCIK tarafından hazırlanan "TokenPack: 0/1 Sırt Çantası Problemi ile LLM Bağlam Penceresi Seçimi" adlı tez çalışması, Manisa Celal Bayar Üniversitesi Hasan Ferdi Turgutlu Teknoloji Fakültesi Yazılım Mühendisliği Bölümünde Lisans Bitirme Tezi kapsamında hazırlanmıştır.

Danışman: Ersin ASLAN

Jüri Üyesi: ................................................

Jüri Üyesi: ................................................

[[PAGEBREAK]]

# TAAHHÜTNAME

Bu tezin Manisa Celal Bayar Üniversitesi Hasan Ferdi Turgutlu Teknoloji Fakültesi Yazılım Mühendisliği Bölümünde, akademik ve etik kurallara uygun olarak yazıldığını ve kullanılan tüm literatür bilgilerinin kaynak gösterilerek tezde yer aldığını beyan ederim.

Metehan KIZILCIK

[[PAGEBREAK]]

# İÇİNDEKİLER

[[TOC]]

[[PAGEBREAK]]

# SİMGELER VE KISALTMALAR DİZİNİ

| Kısaltma | Açıklama |
|---|---|
| BM25 | Best Matching 25; kelime tabanlı bilgi erişim skorlama yöntemi |
| CLI | Command Line Interface; komut satırı arayüzü |
| DP | Dynamic Programming; dinamik programlama |
| LLM | Large Language Model; büyük dil modeli |
| MCP | Model Context Protocol; model bağlam protokolü |
| MMR | Maximal Marginal Relevance |
| NP-Hard | Polinomsal zamanda çözümü bilinen genel algoritması olmayan zorluk sınıfı |
| QASPER | Bilimsel makaleler üzerinde soru-cevap veri kümesi |
| RAG | Retrieval-Augmented Generation; erişim destekli üretim |
| SA | Simulated Annealing; benzetimli tavlama |
| Token | Dil modelinin işlediği alt kelime/parça birimi |

[[PAGEBREAK]]

# ŞEKİLLER DİZİNİ

Bu tezde ana bulgular tablolar üzerinden sunulmuştur. Sunum ve tez savunması için hazırlanan görseller `presentation/` klasöründe ayrıca tutulmaktadır.

[[PAGEBREAK]]

# TABLO DİZİNİ

| Tablo | Başlık |
|---|---|
| Tablo 3.1 | Çalışmada kullanılan materyal ve veri kaynakları |
| Tablo 3.2 | Karşılaştırılan seçim algoritmaları |
| Tablo 3.3 | `production` ve `paper-180` profilleri |
| Tablo 3.4 | Değerlendirme ölçütleri |
| Tablo 4.1 | N=1000 için eşleşmiş algoritma karşılaştırması |
| Tablo 4.2 | DP ölçeklenmesi ve timeout davranışı |
| Tablo 4.3 | Parçalama ablasyonu |
| Tablo 4.4 | Değer fonksiyonu ablasyonu |
| Tablo 4.5 | QASPER seçici değerlendirmesi |
| Tablo 4.6 | QASPER sıkıştırma karşılaştırması |
| Tablo 4.7 | LongBench-v2 83-case pilotu |
| Tablo 4.8 | LongBench-v2 180-case ana sonuç |
| Tablo 4.9 | 180-case eşleşmiş karşılaştırmalar |
| Tablo 4.10 | 36-case XGB negatif sonucu |

[[PAGEBREAK]]

# TEŞEKKÜR

Bitirme tezi sürecinde konu seçimi, çalışma yönü ve rapor hazırlığı konularında desteğini esirgemeyen danışman hocam Sayın Ersin ASLAN'a teşekkür ederim. Ayrıca öğrenim hayatım boyunca beni destekleyen aileme ve proje geliştirme sürecinde açık kaynak yazılım ekosisteminden yararlanmamı sağlayan tüm geliştirici topluluklarına teşekkür ederim.

Metehan KIZILCIK

Manisa, 2026

[[PAGEBREAK]]

# ÖZET

**Lisans Tezi**

**TokenPack: 0/1 Sırt Çantası Problemi ile LLM Bağlam Penceresi Seçimi**

**Metehan KIZILCIK**

**Manisa Celal Bayar Üniversitesi**

**Hasan Ferdi Turgutlu Teknoloji Fakültesi**

**Yazılım Mühendisliği Bölümü**

**Danışman: Ersin ASLAN**

Bu tez çalışmasında 0/1 Sırt Çantası Problemi, büyük dil modellerinde sınırlı bağlam penceresine en yararlı belge parçalarını yerleştirme problemiyle ilişkilendirilmiştir. TokenPack yaklaşımında uzun belgeler anlamsal ve yapısal bütünlüğü korunarak parçalara ayrılmakta; her parça token sayısı bakımından ağırlık, sorguya göre kanıt değeri bakımından ise değer olarak modellenmektedir. Böylece bağlam penceresi kapasitesi altında hangi parçaların seçileceği klasik bir bütçe kısıtlı optimizasyon problemi olarak ele alınmaktadır.

Çalışmanın algoritmik kısmında dinamik programlama, değer yoğunluklu açgözlü seçim, değer tabanlı açgözlü seçim, hafiflik öncelikli seçim, rastgele uygulanabilir seçim ve benzetimli tavlama yöntemleri karşılaştırılmaktadır. Uygulama kısmında ise TokenPack işlem hattı; yapı farkındalıklı parçalama, evidence-hybrid skorlama, bütçe denetimli seçim ve isteğe bağlı sıkıştırma adımlarıyla açıklanmaktadır.

Deneysel değerlendirme dört katmanda yürütülmüştür. Sentetik sırt çantası deneylerinde dinamik programlamanın optimum sonuç verdiği ancak durum uzayı büyüdükçe pratik olmaktan çıktığı; değer yoğunluklu açgözlü seçimin ise çok daha hızlı olurken optimuma çok yakın kaldığı gözlenmiştir. QASPER deneylerinde seçim öncelikli yaklaşımın, yaklaşık aynı token tasarrufunda yalnızca istem sıkıştırmaya göre daha yüksek sözlüksel kanıt koruması sağladığı görülmüştür. LongBench-v2 83-case pilotunda TokenPack 37/83 doğru cevaba ulaşırken tam bağlam 32/83 ve üretim RAG 34/83 düzeyinde kalmıştır. 180-case ana deneyde TokenPack 72/180, tam bağlam 74/180 ve üretim RAG 60/180 doğru cevap üretmiştir; TokenPack bağlam token'larında %44,35 tasarruf sağlamıştır. TokenPack ile üretim RAG arasındaki +6,67 puanlık fark Holm düzeltmesi sonrası p=0,0869 olduğundan bu bulgu istatistiksel olarak kanıtlanmış üstünlük değil, umut verici bir eğilim olarak yorumlanmalıdır.

Tezin nihai iddiası verimlilik ve parity iddiasıdır: TokenPack, tam bağlama yakın nokta tahmini doğruluğu korurken bağlam maliyetini belirgin biçimde azaltmaktadır. Çalışma, knapsack soyutlamasının bütçe kısıtlı bağlam seçimi için yararlı olduğunu gösterirken, knapsack tabanlı seçicinin evrensel olarak en iyi RAG kuralı olduğunu iddia etmemektedir.

**Anahtar Kelimeler:** 0/1 sırt çantası, büyük dil modeli, RAG, bağlam penceresi, token bütçesi, dinamik programlama, TokenPack

**2026**

[[PAGEBREAK]]

# ABSTRACT

**Undergraduate Thesis**

**TokenPack: LLM Context Window Selection with the 0/1 Knapsack Problem**

**Metehan KIZILCIK**

**Manisa Celal Bayar University**

**Hasan Ferdi Turgutlu Faculty of Technology**

**Department of Software Engineering**

**Supervisor: Ersin ASLAN**

This thesis relates the 0/1 Knapsack Problem to the task of selecting the most useful document chunks for the limited context window of large language models. In the TokenPack approach, long documents are split into structurally and semantically coherent chunks. Each chunk is represented as an item whose weight is its token count and whose value is a query-conditioned evidence score. The available context window is modeled as the capacity constraint.

The algorithmic part compares exact dynamic programming with practical heuristics such as value-density greedy selection, value greedy selection, lightest-first selection, random feasible selection, and simulated annealing. The application part explains the TokenPack pipeline, including structure-aware chunking, evidence-hybrid scoring, budget-aware packing, and optional prompt compression.

The experimental evaluation is organized in four layers. Synthetic knapsack experiments show that dynamic programming is optimal but becomes impractical as the state space grows, while value-density greedy remains much faster and very close to the optimum on the tested solvable instances. QASPER experiments show that selection-first packing preserves more lexical evidence than prompt compression at approximately matched token savings. In an exploratory 83-case LongBench-v2 pilot, TokenPack answers 37/83 cases correctly, compared with 32/83 for full context and 34/83 for production RAG. In the primary 180-case experiment, TokenPack answers 72/180 cases correctly, full context answers 74/180, and production RAG answers 60/180; TokenPack saves 44.35% of context tokens. The +6.67 percentage-point difference between TokenPack and production RAG has a Holm-adjusted p-value of 0.0869, so it is suggestive rather than confirmatory.

The final claim of the thesis is efficiency with parity: TokenPack substantially reduces context cost while preserving point-estimate accuracy close to full context. The thesis shows that the knapsack abstraction is useful for budget-constrained context selection, but it does not claim that a knapsack-based selector is universally the best retrieval rule.

**Keywords:** 0/1 knapsack, large language model, RAG, context window, token budget, dynamic programming, TokenPack

**2026**

[[PAGEBREAK]]

# 1. GİRİŞ

Büyük dil modelleri (LLM), uzun belgelerden soru cevaplama, kod tabanı inceleme, akademik metin özetleme ve belge tabanlı karar destek gibi birçok yazılım mühendisliği uygulamasında kullanılmaktadır. Ancak bu modellerin işleyebildiği bağlam penceresi sınırlıdır. Bir belge veya proje klasörü modelin kabul edebileceğinden daha fazla token içerdiğinde, tüm içeriği doğrudan modele vermek hem maliyetli hem de çoğu zaman gürültülüdür. Bu nedenle modelin önüne yerleştirilecek bağlamın seçilmesi başlı başına bir optimizasyon problemidir.

TokenPack projesi bu problemi 0/1 Sırt Çantası Problemi ile modellemektedir. Klasik problemde her nesnenin bir ağırlığı ve değeri vardır; çantanın kapasitesi aşılmadan toplam değeri en yüksek nesne kümesi seçilir. LLM bağlam seçimi için bu yapı doğrudan karşılık bulur: belge parçaları nesne, token sayıları ağırlık, sorguya göre hesaplanan yararlılık skorları değer, bağlam penceresi ise kapasite olarak düşünülür.

Bu çalışma iki katmanlıdır. İlk katmanda 0/1 Sırt Çantası Problemi için kesin ve sezgisel algoritmaların çalışma zamanı, ölçeklenebilirlik ve optimumdan sapma özellikleri incelenir. İkinci katmanda ise aynı bütçe kısıtlı seçim fikri, uzun belgelerden LLM bağlamı oluşturma amacıyla TokenPack işlem hattına uygulanır. Böylece klasik algoritma analizi ile güncel bir yapay zeka mühendisliği problemi aynı çerçevede ele alınır.

## 1.1. Problem Tanımı

Uzun belgelerde veya büyük kod tabanlarında her bilgi parçası aynı derecede yararlı değildir. Sabit sayıda parça seçen top-k yaklaşımları, parçaların token uzunluklarını hesaba katmadığı için bağlam bütçesini verimsiz kullanabilir. Sadece en kısa parçaları seçmek ise anlamlı kanıtları kaçırabilir. Bu durumda amaç, belirli bir token kapasitesi altında sorguya en çok katkı sağlayacak parçaları seçmektir.

Bu tezde problem, n adet aday parçanın her biri için değer $v_i$ ve ağırlık $w_i$ tanımlanarak modellenmiştir. Seçim değişkeni $x_i$ ilgili parçanın seçilip seçilmediğini belirtir. Amaç toplam değeri en büyüklemek, kısıt ise toplam token ağırlığının $C$ kapasitesini aşmamasıdır. Bu biçimlendirme LLM bağlam seçimini ölçülebilir, karşılaştırılabilir ve algoritmik olarak analiz edilebilir hale getirir.

## 1.2. Tezin Amacı

Tezin temel amacı, 0/1 Sırt Çantası Probleminin hem klasik algoritmik özelliklerini incelemek hem de bu problemin LLM bağlam penceresi seçimi için nasıl kullanılabileceğini göstermektir. Bu kapsamda dinamik programlamanın optimum çözüm üretme avantajı ile yüksek kapasite ve büyük aday havuzlarında ortaya çıkan ölçeklenebilirlik sorunu birlikte ele alınmaktadır.

Uygulama açısından amaç, TokenPack adlı bir işlem hattı ile uzun belgeleri daha küçük fakat kanıt yoğun bağlamlara dönüştürmektir. Çalışma; parçalama, gömme, skorlama, seçim ve isteğe bağlı sıkıştırma adımlarını bir bütün olarak inceleyerek, sınırlı token bütçesi altında bilgi kaybını azaltmayı hedeflemektedir.

## 1.3. Araştırma Soruları

Bu tez aşağıdaki araştırma sorularına yanıt arar:

- **AS1:** 0/1 Sırt Çantası Problemi için kesin dinamik programlama ile pratik sezgisel yöntemler, artan örnek boyutlarında çalışma zamanı ve optimumdan sapma açısından nasıl davranır?
- **AS2:** LLM bağlam seçimi, token bütçesi ve sorguya bağlı kanıt değeri üzerinden 0/1 sırt çantası modeline nasıl dönüştürülebilir?
- **AS3:** Seçim öncelikli TokenPack yaklaşımı, kanıt koruma ve uçtan uca cevap doğruluğu açısından tam bağlam ve üretim RAG baseline'larına göre nasıl konumlanır?
- **AS4:** Knapsack tabanlı seçim, istem sıkıştırma yöntemlerine göre hangi koşullarda avantaj sağlar; hangi koşullarda avantaj sağlamaz?

## 1.4. Çalışmanın Kapsamı ve Katkıları

Bu çalışmanın başlıca katkıları aşağıdaki şekilde özetlenebilir:

- 0/1 Sırt Çantası Problemi için dinamik programlama, açgözlü sezgiseller, rastgele uygulanabilir seçim ve benzetimli tavlama yaklaşımlarının aynı örnekler üzerinde karşılaştırılması.
- LLM bağlam penceresi seçiminin token bütçesi, parça değeri ve kapasite kavramlarıyla klasik sırt çantası modeline dönüştürülmesi.
- Yapı farkındalıklı anlamsal parçalama ve evidence-hybrid skorlama ile sorguya bağlı parça değerlerinin hesaplanması.
- QASPER ve LongBench-v2 gibi veri kümeleri üzerinde kanıt koruma, token tasarrufu, doğruluk ve gecikme ölçütleriyle deneysel değerlendirme.
- Seçim öncelikli bağlam azaltma yaklaşımının, salt istem sıkıştırma yöntemlerinden kavramsal olarak ayrıştırılması.
- Üretim kullanımı için `production` ve tez deneylerini birebir tekrarlayan `paper-180` profillerinin tanımlanması.
- MCP üzerinden yerel çalışma alanlarına güvenli ve kompakt biçimde bağlam paketleme desteği.

## 1.5. Tez Organizasyonu

Tezin ikinci bölümü 0/1 Sırt Çantası Problemi, LLM bağlam penceresi, RAG, parçalama, gömme, skorlama ve istem sıkıştırma konularındaki genel bilgileri ve ilgili çalışmaları sunar. Üçüncü bölüm materyal, TokenPack işlem hattı, karşılaştırılan algoritmalar, deney tasarımı, ölçütler ve istatistiksel analiz yöntemini açıklar. Dördüncü bölüm sentetik sırt çantası, QASPER, LongBench-v2 83-case, LongBench-v2 180-case ve 36-case XGB deneylerinin bulgularını raporlar. Beşinci bölüm bulguları yorumlar, geçerlilik tehditlerini ve mühendislik derslerini tartışır. Altıncı bölüm sonuçları özetler, katkıları vurgular ve gelecek çalışma önerilerini sunar.

[[PAGEBREAK]]

# 2. GENEL BİLGİLER

## 2.1. 0/1 Sırt Çantası Problemi

0/1 Sırt Çantası Problemi, kombinatoryal optimizasyonun temel NP-Hard problemlerinden biridir. Problemde her nesne ya bütünüyle seçilir ya da hiç seçilmez; nesnelerin bölünmesine izin verilmez. Bu nedenle kesirli sırt çantası probleminden farklı olarak değer yoğunluğuna göre sıralama her zaman optimum sonucu garanti etmez.

### 2.1.1. Matematiksel Formülasyon

$n$ adet nesne, her nesne için değer $v_i$ ve ağırlık $w_i$, ve kapasite $C$ verildiğinde problem şu şekilde yazılır:

$$\max \sum_{i=1}^{n} v_i x_i$$

$$\text{kısıt: } \sum_{i=1}^{n} w_i x_i \le C, \quad x_i \in \{0,1\}$$

Burada $x_i=1$ nesnenin seçildiğini, $x_i=0$ ise seçilmediğini gösterir. LLM bağlam seçiminde $w_i$ parçanın token sayısı, $v_i$ parçanın sorguya göre kanıt değeri, $C$ ise kullanılabilir bağlam bütçesidir.

### 2.1.2. Dinamik Programlama

Dinamik programlama, kapasite ve nesne sayısına bağlı bir durum uzayı kurarak optimum çözümü bulur. Tek boyutlu değer tablosu ve seçimleri geri izlemek için ikinci bir tablo kullanılır. Zaman karmaşıklığı $O(nC)$, bellek karmaşıklığı $O(nC)$ veya geri izleme optimizasyonuyla $O(C)$ düzeyindedir. Bu karmaşıklık sözde polinomsaldır: kapasite sayısal olarak büyüdükçe yöntem pratik olmaktan uzaklaşır.

### 2.1.3. Açgözlü Sezgiseller

Açgözlü yöntemler, bir sıralama ölçütüne göre nesneleri gezer ve sığdığı sürece seçer. Değer yoğunluklu açgözlü seçim $v_i/w_i$ oranını kullanır ve genellikle güçlü bir yaklaşımdır. Değer tabanlı açgözlü seçim yalnızca $v_i$ değerine bakar; ağırlığı göz ardı ettiği için büyük ve orta değerli nesneleri seçerek daha iyi kombinasyonları engelleyebilir. Hafiflik öncelikli seçim ise yalnızca $w_i$ değerini küçültmeye çalışır ve anlamsal değeri göz ardı edebilir.

### 2.1.4. Benzetimli Tavlama

Benzetimli tavlama (SA), başlangıçta uygulanabilir bir çözümden yola çıkar ve komşu çözümleri ekleme/çıkarma hamleleriyle keşfeder. Sıcaklık parametresi azaldıkça kötü hamleleri kabul etme olasılığı düşer. Bu yöntem, açgözlü seçimden daha fazla keşif yapar; ancak ek maliyet getirir. Bu tezde SA, başlangıç çözümü olarak yoğunluklu açgözlü çözümü kullanır ve sıcaklık ile iterasyon sayısını örnek boyutuna göre ölçekler.

### 2.1.5. Karmaşıklık Karşılaştırması

Açgözlü yöntemler sıralama nedeniyle $O(n \log n)$ zaman ve düşük bellek kullanır. Dinamik programlama $O(nC)$ zaman kullanır. Bu fark, büyük token bütçelerinde ve büyük aday havuzlarında belirginleşir. Bu nedenle pratik bir sistemde önce gömme benzerliğiyle aday havuzu küçültmek, sonra kesin veya güçlü sezgisel seçimi bu havuz içinde çalıştırmak mantıklı bir hibrit tasarımdır.

## 2.2. Büyük Dil Modellerinde Bağlam Penceresi

Büyük dil modelleri metni token adı verilen alt birimler halinde işler. Modelin aynı anda görebildiği token sayısı bağlam penceresiyle sınırlıdır. Nominal bağlam uzunlukları artsa bile, çok uzun belgeleri doğrudan modele vermek işlem süresi, maliyet, dikkat dağılımı ve cevap kalitesi açısından sorun oluşturabilir. "Lost in the middle" olarak bilinen olgu, uzun bağlamın ortasındaki bilgilerin model tarafından daha zayıf kullanılabildiğini göstermektedir.

Bu nedenle uzun bağlamlı uygulamalarda temel soru yalnızca ne kadar büyük pencere kullanılacağı değildir. Daha önemli soru, pencerenin hangi bilgiyle doldurulacağıdır. TokenPack bu noktada belge seçimini değil, belge içindeki parça seçimini optimize etmeye odaklanır.

## 2.3. RAG ve Bütçe Kısıtlı Bilgi Seçimi

Retrieval-Augmented Generation (RAG), dil modeline dış kaynaklardan alınan bilgileri sağlayarak cevap üretimini destekleyen bir yaklaşımdır. Klasik RAG sistemlerinde belgeler parçalara ayrılır, sorguyla benzer parçalar vektör arama veya kelime tabanlı arama ile bulunur ve en yüksek skorlu parçalar modele verilir.

Bu yaklaşım etkili olmakla birlikte sabit top-k seçimi token bütçesini doğrudan optimize etmez. Uzun ve orta derecede yararlı bir parça, kısa ve yüksek değerli birkaç parçanın önünü kapatabilir. Bu nedenle bütçe kısıtlı bilgi seçimi, RAG sistemlerinde daha dengeli bir bağlam oluşturma ihtiyacından doğar. TokenPack, top-k yerine toplam token ağırlığını açık bir kısıt olarak ele alır.

## 2.4. Parçalama, Gömme ve Değer Skorlama

Belge parçalama, optimizasyon aşamasının kalitesini doğrudan etkiler. Parçalar çok küçük olursa bağlam kopuk hale gelir; çok büyük olursa kapasite verimsiz kullanılır. TokenPack varsayılan olarak yapı farkındalıklı anlamsal parçalama kullanır. Bu yöntem başlık, paragraf, dosya sınırı, kod sembolü ve belge sırası gibi bilgileri korurken, uyumlu bloklar içinde anlamsal konu kaymalarını da dikkate alır.

Değer skorlama aşamasında parçanın sorguya katkısı tahmin edilir. TokenPack'in üretim yolunda evidence-hybrid skoru kullanılmaktadır. Bu skor; gömme benzerliği, BM25 kelime eşleşmesi, sorgu terimi kapsamı, yapısal öncelik ve komşu parça uyumu gibi sinyalleri birleştirir. Skorlar öğrenilmiş optimum katsayılar olarak değil, açık ve yorumlanabilir mühendislik katsayıları olarak değerlendirilmelidir.

$$v_i = 0.35 c_i + 0.25 b_i + 0.20 q_i + 0.15 s_i + 0.05 h_i$$

Burada $c_i$ normalize gömme benzerliği, $b_i$ normalize BM25 skoru, $q_i$ sorgu terimi kapsamı, $s_i$ yapısal öncelik ve $h_i$ komşu parça uyumudur. Katsayılar sistematik bir kalibrasyonla değil, mühendislik yargısı ve ablasyon geri bildirimiyle belirlenmiştir. Bu nedenle model, şeffaf bir kanıt seçimi sezgiseli olarak okunmalıdır.

## 2.5. İstem Sıkıştırma Yaklaşımları

LLMLingua ve LongLLMLingua gibi istem sıkıştırma yöntemleri, oluşturulmuş bağlamı token düzeyinde kısaltmayı amaçlar. Bu yöntemler seçimden sonra maliyeti daha da azaltmak için yararlı olabilir. Ancak sıkıştırma, hangi belgenin veya parçanın bağlama gireceği sorusunu tek başına çözmez; daha çok seçilmiş metnin daha kısa ifade edilmesine odaklanır.

TokenPack'in seçim öncelikli yaklaşımı bu nedenle tamamlayıcıdır. Önce kanıt taşıma olasılığı yüksek parçalar seçilir, daha sonra gerekirse seçilen bağlam üzerinde sıkıştırma uygulanır. Böylece bağlam azaltma işlemi rastgele veya yalnızca token düzeyi değil, sorgu ve kanıt değeri odaklı hale gelir.

## 2.6. İlgili Çalışmalar ve Konumlandırma

Knapsack problemi, kombinatoryal optimizasyon literatüründe kapsamlı biçimde incelenmiştir. Karp'ın indirgenebilirlik çalışması problemi NP-Hard sınıfına yerleştirir; Martello ve Toth klasik algoritmaları sistematik biçimde ele alır. Çok boyutlu, çok amaçlı ve çok seçimli knapsack varyantları da literatürde yer alır.

RAG literatürü, dil modellerine dış bilgi sağlamanın etkisini göstermiştir. Ancak bağlam penceresi büyüdükçe yalnızca daha fazla metin vermek her zaman daha iyi sonuç üretmez. Uzun bağlam yöntemleri, dikkat seyreltme, bağlam budama ve KV-cache seçimi gibi yaklaşımlar bu sorunun farklı katmanlarını ele alır. LLMLingua ailesi ise istem sıkıştırmaya odaklanır.

Bu tez, knapsack soyutlamasını klasik algoritma analizi ile LLM bağlam seçimi arasında bir köprü olarak kullanır. Katkı, knapsack'ın evrensel olarak en iyi RAG kuralı olduğunu göstermek değildir. Katkı, bütçe kısıtlı seçimin doğru soyutlama olduğunu, çözücü kalitesi ile değer fonksiyonu kalitesinin ayrıştırılması gerektiğini ve mevcut değer fonksiyonu altında daha basit bir bütçe denetimli seçicinin güçlü bir pratik baseline olduğunu göstermektir.

[[PAGEBREAK]]

# 3. MATERYAL VE YÖNTEM

## 3.1. Araştırma Tasarımı

Bu çalışma, tasarım bilimi ve deneysel değerlendirme yaklaşımını birleştirir. Önce 0/1 Sırt Çantası Problemi için kesin ve sezgisel algoritmalar aynı sentetik örnekler üzerinde karşılaştırılır. Ardından aynı bütçe kısıtlı seçim fikri, TokenPack adlı yazılım artefaktı içinde LLM bağlam seçimine uygulanır. Değerlendirme, kanıt koruma proxy'lerinden uçtan uca çoktan seçmeli cevap doğruluğuna kadar farklı katmanlarda yürütülür.

Bu tasarımın amacı, yalnızca tek bir benchmark skorunu büyütmek değildir. Amaç, knapsack soyutlamasının nerede yararlı olduğunu, nerede sınırlı kaldığını ve hangi iddiaların veri tarafından desteklendiğini açıkça göstermektir.

## 3.2. Materyal

Bu tez çalışmasının materyali, TokenPack adlı Python paketinin kaynak kodu, algoritma analizi için üretilen sentetik sırt çantası örnekleri, QASPER doğrulama kümesi üzerinde hazırlanan kanıt koruma deneyleri ve LongBench-v2 üzerinde yürütülen uzun bağlamlı soru-cevap deneylerinden oluşmaktadır.

**Tablo 3.1. Çalışmada kullanılan materyal ve veri kaynakları**

| Materyal | Kaynak | Kullanım amacı |
|---|---|---|
| Sentetik knapsack örnekleri | Üretilen rastgele örnekler | Algoritma karşılaştırması |
| QASPER validation | Dasigi ve ark. (2021) | Kanıt koruma ve sıkıştırma proxy'leri |
| LongBench-v2 | Bai ve ark. (2024) | Uçtan uca çoktan seçmeli cevap doğruluğu |
| TokenPack kaynak kodu | `src/tokenpack` | İşlem hattı ve seçiciler |
| Deney betikleri | `submission/` | Tekrarlanabilir değerlendirme |
| Sonuç artefaktları | `submission/results/` | Raporlanan sayılar |

TokenPack işlem hattında temel modüller şunlardır: `chunking.py` belgeyi parçalara ayırır; `embeddings.py` gömme modelini hazırlar; `scoring.py` evidence-hybrid değer skorunu üretir; `selectors.py` bütçe denetimli seçim algoritmalarını uygular; `pipeline.py` ve `cli.py` bu adımları kullanıcı komutlarıyla çalıştırılabilir hale getirir.

### 3.2.1. Sentetik Sırt Çantası Örnekleri

Sentetik deneylerde $N \in \{100, 500, 1000, 5000, 10000\}$ için rastgele değer ve ağırlıklar üretilmiştir. Her ayar 100 farklı rastgele tohumla tekrarlanmıştır. Dinamik programlama, $nC \le 5.000.000$ durum sayısına kadar kesin baseline olarak çalıştırılmış; daha büyük durum uzaylarında timeout olarak işaretlenmiştir. Bu eşik, kesin yöntemin pratik sınırını temsil eder.

### 3.2.2. QASPER

QASPER, bilimsel makaleler üzerinde bilgi arayan sorular ve kanıt açıklamaları içeren bir veri kümesidir. Bu tezde QASPER validation örnekleri kullanılmıştır. Seçici değerlendirmesinde 861 soru ve 276 makale; sıkıştırma karşılaştırmasında ise 200 soru ve 77 makale yer alır. QASPER deneyleri, nihai cevap kalitesini değil, seçilen bağlamın altın kanıtı ne ölçüde koruduğunu ölçer.

### 3.2.3. LongBench-v2

LongBench-v2, uzun bağlamlı çoktan seçmeli sorular içeren bir benchmark'tır. Bu tezde iki ana ölçek kullanılmıştır: 83-case exploratory pilot ve 180-case primary experiment. 180-case örneklem, 503-case önbellekten 8k-100k cl100k token aralığında, alan ve resmi uzunluk etiketine göre tabakalı olarak seçilmiştir. Resmi long etiketli sorular bağlam penceresi kuralı nedeniyle dışlanmıştır; bu nedenle sonuçlar benchmark'ın tamamına genellenmemelidir.

### 3.2.4. Yazılım Artefaktı

TokenPack, Python 3 ile geliştirilmiş açık kaynak bir bağlam paketleme aracıdır. Temel kullanım `tokenpack-rag pack` komutuyla bir dosya veya klasörü Markdown bağlam dosyasına dönüştürmektir. Araç ayrıca yerel stdio MCP sunucusu üzerinden ajanlara `pack_context` ve `read_packed_context` araçlarını sunar. MCP varsayılanı `production` profilidir; tez deneylerini birebir tekrarlamak için `paper-180` profili kullanılır.

## 3.3. TokenPack İşlem Hattı

TokenPack işlem hattı aşağıdaki adımlardan oluşmaktadır:

1. Belge veya klasör girdisi okunur; desteklenen metin, PDF, Office, veri ve kod dosyaları metne dönüştürülür.
2. Metin, yapı farkındalıklı anlamsal parçalama ile aday parçalara ayrılır. Her parçada kaynak sırası, dosya yolu, sayfa veya satır bilgisi gibi üstveriler korunur.
3. Parçalar ve sorgu gömme uzayına dönüştürülür. Varsayılan model `sentence-transformers/all-MiniLM-L6-v2` olarak belirlenmiştir.
4. Her parça için token sayısı ağırlık, evidence-hybrid skoru değer olarak hesaplanır.
5. Seçim algoritması kapasiteyi aşmadan parça kümesini belirler.
6. Seçilen parçalar, profilin belirlediği sırada LLM'e verilecek bağlam dosyasına aktarılır.
7. İsteğe bağlı olarak LLMLingua/LongLLMLingua ile ikinci aşama sıkıştırma uygulanır.

### 3.3.1. Girdi ve Parçalama

Yapı farkındalıklı parçalama, belgeyi önce başlık, paragraf, kod bloğu ve dosya sınırları gibi yapısal bloklara ayırır. Ardından uyumlu bloklar içinde anlamsal konu kaymalarını dikkate alarak hedef token aralığına yakın parçalar oluşturur. Bu yaklaşım, yalnızca sabit karakter penceresi kullanan parçalamaya göre bağlam bütünlüğünü daha iyi korur.

### 3.3.2. Gömme ve Skorlama

Gömme modeli, sorgu ve parçaları aynı vektör uzayına taşır. Evidence-hybrid skor, gömme benzerliğini BM25, sorgu terimi kapsamı, yapısal öncelik ve komşu parça uyumu ile birleştirir. Bu bileşenler, yalnızca anlamsal benzerliğe dayanan seçimin kaçırabileceği sözlüksel ve yapısal sinyalleri yakalamayı amaçlar.

### 3.3.3. Bütçe ve Seçim

Bağlam bütçesi, kaynak token sayısının bir oranı olarak otomatik hesaplanabilir veya elle verilebilir. Otomatik modda varsayılan oran 0,50'dir; alt ve üst sınırlarla kırpılır. Yanıt için ayrılan token payı bütçeden düşülerek seçim bütçesi elde edilir. Seçim algoritması bu bütçe altında parçaları seçer.

### 3.3.4. Bağlam Oluşturma ve Sıkıştırma

Seçilen parçalar, `source` veya `score` sırasına göre birleştirilir. `source` sırası belge akışını korur; `score` sırası en yüksek kanıt değerli parçaları başa alır. İsteğe bağlı sıkıştırma aşamasında LLMLingua/LongLLMLingua, seçilmiş bağlam üzerinde çalışır. Bu tezde ana deneylerde sıkıştırma kullanılmamış; sıkıştırma yalnızca karşılaştırma deneylerinde incelenmiştir.

### 3.3.5. Profiller: `production` ve `paper-180`

**Tablo 3.3. `production` ve `paper-180` profilleri**

| Parametre | `production` | `paper-180` |
|---|---|---|
| Chunk hedefi | 250 token | 650 token |
| Chunk alt sınırı | 40 token | 120 token |
| Chunk üst sınırı | 320 token | 900 token |
| Aday havuzu | 250 | 300 |
| Bağlam sırası | Kaynak sırası | Skor sırası |
| Kullanım | Günlük etkileşim | 180-case deneyini tekrarlama |

Her iki profil de `structure-aware` chunking, `evidence-hybrid` scoring, `budget-top-k` selector ve `budget_ratio=0.50` varsayılanlarını korur. Profiller yalnızca chunk boyutu, aday havuzu ve bağlam sırasını değiştirir; algoritmik varsayılanları sessizce değiştirmez.

## 3.4. Karşılaştırılan Algoritmalar

**Tablo 3.2. Karşılaştırılan seçim algoritmaları**

| Algoritma | Temel fikir | Karmaşıklık | Rol |
|---|---|---|---|
| DP exact | Durum uzayıyla optimum | $O(nC)$ | Kesin baseline |
| Greedy density | $v_i/w_i$ sırası | $O(n \log n)$ | Güçlü pratik sezgisel |
| Greedy value | $v_i$ sırası | $O(n \log n)$ | Zayıf baseline |
| Greedy lightest | Küçük $w_i$ önceliği | $O(n \log n)$ | Token minimizasyonu baseline'ı |
| Random feasible | Rastgele uygulanabilir seçim | $O(n)$ | Alt sınır baseline'ı |
| Simulated annealing | Komşu çözüm keşfi | Örneklemeye bağlı | Meta-sezgisel |
| Budget-top-k | Skor sırasına göre bütçe doldurma | $O(n \log n)$ | Üretim seçicisi |

TokenPack üretim yolunda `budget-top-k` kullanılır. Bu seçici, skor sırasına göre parçaları gezer ve bütçeye sığdığı sürece seçer. QASPER sonuçları, mevcut değer fonksiyonu altında bu basit seçicinin knapsack ve knapsack-redundancy'ye göre genellikle daha yüksek sözlüksel kanıt kapsaması sağladığını göstermiştir. Bu nedenle tez, knapsack'ı evrensel üstün seçici olarak değil, bütçe kısıtlı seçimin analitik çerçevesi ve güçlü bir alternatif olarak konumlandırır.

## 3.5. Deney Tasarımı

### 3.5.1. Sentetik Sırt Çantası Benchmark'ı

Sentetik deneylerde her $N$ değeri için 100 tekrar yapılmıştır. Ölçütler ortalama değer, ortalama çalışma zamanı, optimumdan yüzde sapma, maksimum sapma ve timeout oranıdır. Tüm algoritmalar aynı örnekleri aldığı için karşılaştırma eşleşmiş niteliktedir.

### 3.5.2. Parçalama ve Değer Fonksiyonu Ablasyonları

Parçalama ablasyonunda aynı knapsack çözücü ve aynı evidence-hybrid skor sabit tutulmuş; yalnızca parçalama yöntemi değiştirilmiştir. Değer fonksiyonu ablasyonunda ise parçalama ve çözücü sabit tutulmuş; cosine, hybrid, evidence-hybrid ve knapsack-aware skorlar karşılaştırılmıştır. Bu tasarım, çözücü kalitesi ile değer fonksiyonu kalitesini ayırmayı amaçlar.

### 3.5.3. QASPER Deneyleri

QASPER seçici deneyinde production-RAG, budget-top-k, greedy-density, knapsack ve knapsack-redundancy karşılaştırılmıştır. Bütçeler kaynak token sayısının %20, %30, %40 ve %50'si olarak tanımlanmıştır. QASPER sıkıştırma deneyinde ise Only TokenPack, Only LLMLingua-2 ve TokenPack + LLMLingua-2 zinciri yaklaşık %50 tasarruf noktasında karşılaştırılmıştır.

### 3.5.4. LongBench-v2 83-case Pilotu

83-case pilot, 8k-24k token aralığındaki uygun LongBench-v2 sorularından oluşur. Yöntemler tam bağlam, production-RAG-50, TokenPack hybrid-greedy-50, LongLLMLingua-0.50 ve TokenPack + LongLLMLingua-0.50'dir. Model Qwen/Qwen2.5-14B-Instruct'tır. Doğruluk, tüm planlanan case-method çiftleri üzerinden hesaplanır; eksik veya ayrıştırılamayan sonuçlar yanlış sayılır.

### 3.5.5. LongBench-v2 180-case Ana Deneyi

180-case ana deney, 8k-100k token aralığında tabakalı seçilmiş 180 soru üzerinde tam bağlam, production-RAG-50 ve TokenPack-50 yöntemlerini karşılaştırır. TokenPack tarafında `paper-180` profili kullanılmıştır: 650/120/900 chunk, skor sırası, aday havuzu 300, `budget_ratio=0.50`, sıkıştırma yok. Bu deney tezin birincil uçtan uca kanıtıdır.

### 3.5.6. 36-case XGB Negatif Deneyi

36-case deneyde A tam bağlam, B RRF kontrol ve C frozen XGB karşılaştırılmıştır. Amaç, öğrenilmiş bir seçicinin cevap düzeyinde avantaj sağlayıp sağlamadığını test etmektir. Sonuçlar B ve C arasında sıfır discordant outcome göstermiştir; bu nedenle XGB tezde varsayılan yapılmamıştır.

### 3.5.7. MCP ve Ürünleşme Deneyi

MCP katmanı, yerel çalışma alanında güvenli dosya erişimi, çıktı yolu containment kontrolü, kompakt varsayılan cevap ve token muhasebesi açısından test edilmiştir. Bu bölüm yeni bir model deneyi değil, artefaktın güvenli ve kullanılabilir olmasını doğrulayan mühendislik kontrolüdür.

## 3.6. Değerlendirme Ölçütleri

**Tablo 3.4. Değerlendirme ölçütleri**

| Ölçüt | Tanım | Kullanıldığı deney |
|---|---|---|
| Doğruluk | Doğru cevap / planlanan case sayısı | LongBench |
| Bağlam token tasarrufu | 1 - seçilen token / kaynak token | LongBench, QASPER |
| Prompt token tasarrufu | 1 - gerçek prompt token / tam bağlam prompt token | LongBench |
| Kanıt recall | Altın kanıt terimlerinin ne kadarı korundu | QASPER |
| Coverage@0.80 | Kanıt recall ≥ 0,80 olan soru oranı | QASPER |
| Ortalama sapma | (optimum - bulunan) / optimum | Sentetik knapsack |
| Timeout oranı | Zaman sınırını aşan çalışma oranı | Sentetik knapsack |
| Kaydedilen aşama süresi | Seçim + sıkıştırma + üretim | LongBench latency |

## 3.7. İstatistiksel Analiz

LongBench 180-case sonuçlarında doğruluk için Wilson %95 güven aralığı, eşleşmiş yöntem karşılaştırmaları için McNemar exact testi ve Holm düzeltmesi kullanılmıştır. Farkların güven aralıkları paired bootstrap ile hesaplanmıştır. 83-case metric-v2 analizinde de benzer şekilde paired bootstrap ve exact McNemar kullanılmıştır. Bu analizler, küçük örneklemlerde nokta tahminlerinin belirsizliğini görünür kılmak içindir; istatistiksel anlamlılık ile pratik önem ayrımı korunmuştur.

## 3.8. Tekrarlanabilirlik ve Etik

Tekrarlanabilirlik için proje kaynak kodu, deney betikleri, sonuç tabloları ve LaTeX makale varlıkları `submission/` klasörü altında düzenlenmiştir. Yerel testler `pytest` tabanlı birim ve duman testlerini içerir. MCP varsayılanı güvenli çalışma alanı containment'ı uygular; `--allow-any-path` yalnızca güvenilen yerel kurulumlar için önerilir.

Bu tezde kullanılan veri kümeleri kamuya açık araştırma veri kümeleridir. Model çağrıları için kullanılan sağlayıcı ve sürüm bilgileri sonuç artefaktlarında kayıtlıdır. İnsan değerlendirmesi yapılmadığı için cevap kalitesi iddiaları yalnızca otomatik doğruluk ve kanıt koruma proxy'leriyle sınırlıdır.

[[PAGEBREAK]]

# 4. BULGULAR

## 4.1. Sentetik Sırt Çantası Sonuçları

Sentetik deneyler, kesin ve sezgisel algoritmalar arasındaki klasik ödünleşimi açık biçimde göstermiştir. N=1000 için 100 eşleşmiş koşunun sonuçları Tablo 4.1'de özetlenmiştir.

**Tablo 4.1. N=1000 için eşleşmiş algoritma karşılaştırması (100 koşu)**

| Algoritma | Ortalama değer | Ortalama süre (ms) | Sapma (%) | %95 GA | Hızlanma |
|---|---:|---:|---:|---:|---:|
| DP exact | 111281,2 | 56,644 | 0,00 | 0,00 | -- |
| Greedy density | 111252,4 | 0,209 | 0,03 | 0,01 | 271,3x |
| Simulated annealing | 111252,4 | 3,784 | 0,03 | 0,01 | 15,0x |
| Greedy lightest | 95924,7 | 0,150 | 13,84 | 0,38 | 376,4x |
| Greedy value | 40785,1 | 0,147 | 63,30 | 0,65 | 386,4x |
| Random feasible | 20897,2 | 0,173 | 81,20 | 0,43 | 326,8x |

DP optimumu garanti eder, ancak 56,644 ms ile en yavaş yöntemdir. Değer yoğunluklu açgözlü seçim 0,209 ms'de çalışır ve ortalama sapması yalnızca %0,03'tür. Bu, yaklaşık 271 kat hızlanma ile neredeyse optimum kalite anlamına gelir. Buna karşılık değer tabanlı açgözlü seçim %63,30, rastgele uygulanabilir seçim %81,20 sapma gösterir. Hafiflik öncelikli seçim ise %13,84 sapma ile token minimizasyonunun tek başına yeterli olmadığını kanıtlar.

**Tablo 4.2. DP ölçeklenmesi ve timeout davranışı**

| N | Kapasite | nC durum sayısı | Timeout oranı |
|---:|---:|---:|---:|
| 100 | 500 | 50.000 | 0,00 |
| 500 | 750 | 375.000 | 0,00 |
| 1000 | 1000 | 1.000.000 | 0,00 |
| 5000 | 1500 | 7.500.000 | 1,00 |
| 10000 | 2000 | 20.000.000 | 1,00 |

DP, 1.000.000 durum sayısına kadar çalışmış; 7.500.000 ve 20.000.000 durum sayılarında timeout olmuştur. Bu sonuç, $O(nC)$ karmaşıklığının pratik sınırını doğrudan gösterir. Büyük aday havuzlarında önce gömme ile aday havuzunu küçültmek, sonra kesin veya güçlü sezgisel seçimi bu havuz içinde çalıştırmak gerekir.

## 4.2. Parçalama ve Skorlama Ablasyonları

Parçalama ablasyonunda aynı knapsack çözücü ve aynı evidence-hybrid skor kullanılmıştır. Sonuçlar, yapı farkındalıklı parçalamanın her bütçede üstün olduğunu göstermiştir.

**Tablo 4.3. Parçalama ablasyonu**

| Parçalayıcı | Bütçe | Parça sayısı | Ort. token | Terim recall | Tam kanıt | Kullanılan token | Doluluk |
|---|---:|---:|---:|---:|---:|---:|---:|
| semantic-threshold | %1 | 1332 | 124,610 | 0,798 | 0,583 | 1658,667 | 1,000 |
| semantic-threshold | %3 | 1332 | 124,610 | 0,854 | 0,625 | 4978,833 | 1,000 |
| semantic-threshold | %5 | 1332 | 124,610 | 0,894 | 0,750 | 8278,625 | 0,998 |
| structure-aware | %1 | 639 | 259,800 | 0,979 | 0,958 | 1653,833 | 0,997 |
| structure-aware | %3 | 639 | 259,800 | 1,000 | 1,000 | 4976,417 | 0,999 |
| structure-aware | %5 | 639 | 259,800 | 1,000 | 1,000 | 8296,583 | 1,000 |

%1 bütçede structure-aware parçalama 0,979 terim recall ve 0,958 tam kanıt oranına ulaşırken semantic-threshold 0,798 ve 0,583 düzeyinde kalmıştır. %3 bütçede structure-aware tüm kanıt terimlerini geri kazanmıştır. Bu sonuç, parçalama kararlarının seçim algoritmasından bağımsız olarak sonucu güçlü biçimde etkilediğini gösterir.

**Tablo 4.4. Değer fonksiyonu ablasyonu**

| Skor | Bütçe | Terim recall | Tam kanıt | Kullanılan token | Redundancy |
|---|---:|---:|---:|---:|---:|
| cosine | %1 | 0,410 | 0,083 | 1652,750 | 0,021 |
| cosine | %3 | 0,811 | 0,625 | 4975,583 | 0,020 |
| cosine | %5 | 0,923 | 0,833 | 8296,958 | 0,021 |
| hybrid | %1 | 0,588 | 0,333 | 1654,792 | 0,022 |
| hybrid | %3 | 1,000 | 1,000 | 4975,500 | 0,020 |
| evidence-hybrid | %1 | 0,979 | 0,958 | 1653,833 | 0,025 |
| evidence-hybrid | %3 | 1,000 | 1,000 | 4976,417 | 0,026 |
| knapsack-aware | %1 | 0,826 | 0,708 | 1654,833 | 0,023 |
| knapsack-aware | %3 | 1,000 | 1,000 | 4975,458 | 0,021 |

Değer fonksiyonu ablasyonu, skor tasarımının çözücü seçiminden daha belirleyici olabileceğini göstermiştir. Aynı knapsack çözücü altında cosine skoru %1 bütçede yalnızca 0,410 recall'a ulaşırken evidence-hybrid 0,979'a ulaşmıştır. Bu, "daha iyi çözücü" ile "daha iyi değer modeli" ayrımının altını çizer.

## 4.3. QASPER Seçici Sonuçları

QASPER seçici deneyi 861 soru ve 276 makale üzerinde yürütülmüştür. Skorlama ve parçalama sabit tutulduğu için farklar seçim kuralından kaynaklanır.

**Tablo 4.5. QASPER seçici değerlendirmesi (özet)**

| Seçici | Bütçe | Kanıt recall | Tam kanıt | Ort. token |
|---|---:|---:|---:|---:|
| budget-top-k | %20 | 0,771 | 0,525 | 982,549 |
| knapsack | %20 | 0,750 | 0,476 | 982,549 |
| Prod-RAG | %20 | 0,758 | 0,515 | 982,549 |
| budget-top-k | %50 | 0,936 | 0,865 | 2457,100 |
| knapsack | %50 | 0,936 | 0,856 | 2457,100 |
| Prod-RAG | %50 | 0,931 | 0,852 | 2457,100 |

Sonuçlar knapsack için temiz bir üstünlük göstermez. Budget-top-k, test edilen her bütçede en yüksek veya en yükseklerden biri olan sözlüksel kanıt kapsamasını sağlamıştır. Knapsack ve knapsack-redundancy rekabetçi kalmakla birlikte biraz daha düşüktür. Bu bulgu, mevcut değer fonksiyonu altında daha basit bütçe denetimli seçicinin güçlü bir pratik baseline olduğunu gösterir.

QASPER maliyet-kalite proxy'sinde TP-HG (TokenPack hybrid-greedy) %50 bütçede %51,0 token tasarrufuyla 0,930 kanıt koruma oranına ulaşmıştır. %70 bütçede 0,978 koruma ve %31,2 tasarruf; %80 bütçede 0,989 koruma ve %21,3 tasarruf elde edilmiştir. Bu, orta bütçelerde kanıt korumanın yüksek kaldığını gösterir.

## 4.4. QASPER Sıkıştırma Karşılaştırması

**Tablo 4.6. QASPER sıkıştırma karşılaştırması (200 soru, 77 makale)**

| Yöntem | Tasarruf | Sözlüksel kanıt kapsaması | Coverage ≥ 0,80 | Cevap-context F1 |
|---|---:|---:|---:|---:|
| Only LLMLingua-2-0.50 | %50,6 | 0,713 | 0,120 | 0,010 |
| Only TokenPack | %51,1 | 0,934 | 0,870 | 0,013 |
| TokenPack + LLMLingua-2-0.50 | %75,9 | 0,632 | 0,035 | 0,018 |
| TokenPack + LLMLingua-2-0.75 | %63,5 | 0,792 | 0,635 | 0,015 |
| TokenPack + LLMLingua-2-0.85 | %58,4 | 0,851 | 0,800 | 0,014 |

Yaklaşık aynı tasarruf düzeyinde (%51,1 ve %50,6) Only TokenPack 0,934 sözlüksel kanıt kapsaması sağlarken Only LLMLingua-2 0,713 düzeyinde kalmıştır. Coverage ≥ 0,80 oranı TokenPack için 0,870, LLMLingua-2 için 0,120'dir. Bu fark, seçim öncelikli yaklaşımın kanıt koruma açısından güçlü olduğunu gösterir. Ancak bu ölçüt sözlüksel bir proxy'dir; anlamsal veya span düzeyinde kanıt koruması iddia edilmemelidir.

## 4.5. LongBench-v2 83-case Pilotu

**Tablo 4.7. LongBench-v2 83-case pilotu**

| Yöntem | Planlanan | Doğru | Doğruluk | Ort. context | Tasarruf |
|---|---:|---:|---:|---:|---:|
| Full context | 83 | 32/83 | 0,386 | 17646 | 0,000 |
| Prod-RAG-50 | 83 | 34/83 | 0,410 | 8720 | 0,506 |
| TP-HG-50 | 83 | 37/83 | 0,446 | 8731 | 0,506 |
| LLL-0.50 | 83 | 30/83 | 0,361 | 8570 | 0,511 |
| TP-HG-50 + LLL-0.50 | 83 | 37/83 | 0,446 | 4468 | 0,746 |

83-case pilotta TokenPack 37/83 doğru cevaba ulaşmıştır. Bu, tam bağlama göre +6,02 puan, production-RAG'a göre +3,61 puanlık bir farktır. Ancak 83-case örneklemin binom belirsizliği yaklaşık ±0,11 düzeyindedir; bu nedenle sonuç hipotez üretici olarak okunmalıdır. TokenPack + LongLLMLingua zinciri aynı 37/83 doğruluğu %74,6 tasarrufla korumuştur; bu eşdeğerlik kanıtı değildir.

## 4.6. LongBench-v2 180-case Ana Sonuç

### 4.6.1. Doğruluk ve Token Verimliliği

**Tablo 4.8. LongBench-v2 180-case ana sonuç**

| Yöntem | Doğru | Doğruluk (%95 Wilson GA) | Ort. context token | Context tasarrufu | Ort. prompt token | Prompt tasarrufu |
|---|---:|---:|---:|---:|---:|---:|
| full-context | 74/180 | %41,11 (34,18-48,41) | 43727,2 | %0,00 | 45656,4 | %0,00 |
| production-rag-50 | 60/180 | %33,33 (26,86-40,50) | 24565,3 | %43,82 | 26578,1 | %41,79 |
| tokenpack-50 | 72/180 | %40,00 (33,12-47,29) | 24333,7 | %44,35 | 26212,1 | %42,59 |

TokenPack 72/180 doğru cevap üretmiştir. Tam bağlam 74/180, production RAG 60/180 düzeyindedir. TokenPack, tam bağlama nokta tahmininde çok yakın kalırken context token'larında %44,35, prompt token'larında %42,59 tasarruf sağlamıştır. Production RAG ise aynı bütçe ölçeğinde %43,82 context tasarrufu sağlamış ancak doğrulukta TokenPack'in gerisinde kalmıştır.

### 4.6.2. Eşleşmiş Karşılaştırmalar

**Tablo 4.9. 180-case eşleşmiş karşılaştırmalar**

| Karşılaştırma | Sadece birinci doğru | Sadece ikinci doğru | Fark (pp) | %95 GA (pp) | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| tokenpack-50 vs full-context | 18 | 20 | -1,11 | [-7,78; +5,56] | 0,8714 | 0,8714 |
| production-rag-50 vs full-context | 12 | 26 | -7,78 | [-14,44; -1,11] | 0,03355 | 0,08688 |
| tokenpack-50 vs production-rag-50 | 19 | 7 | +6,67 | [+1,11; +12,22] | 0,02896 | 0,08688 |

TokenPack ile production RAG arasındaki +6,67 puanlık fark, 19 TokenPack-only doğru ve 7 RAG-only doğru üzerinden hesaplanmıştır. Düzeltilmemiş McNemar p=0,029'dur; ancak üç karşılaştırma için Holm düzeltmesi sonrası p=0,0869 olur. Bu nedenle fark "umut verici"dir, ancak %5 ailevi hata düzeyinde istatistiksel olarak kanıtlanmış değildir.

TokenPack ile tam bağlam arasındaki -1,11 puanlık fark ise pratik olarak küçüktür; ancak bu sonuç eşdeğerlik veya non-inferiority kanıtı değildir. Non-inferiority marjı önceden tanımlanmadığı için bu iddia kurulmamalıdır.

### 4.6.3. Alt Gruplar

180-case alt grup analizleri descriptive düzeydedir. TokenPack'in gözlenen avantajı özellikle Single-Document QA (8 TokenPack-only doğru, 2 RAG-only) ve Multi-Document QA (6'ya 1) alt gruplarında yoğunlaşmıştır. Dialogue-history alt grubunda ise ters yönde 2'ye 3 bir fark vardır. Bu alt grup sayıları küçük olduğu için doğrulayıcı iddia olarak kullanılmamalıdır.

## 4.7. 36-case XGB Negatif Sonucu

**Tablo 4.10. 36-case XGB negatif sonucu**

| Kol | Yöntem | Doğru | Doğruluk |
|---|---|---:|---:|
| A | Full context | 20/36 | %55,6 |
| B | RRF control | 18/36 | %50,0 |
| C | Frozen XGB | 18/36 | %50,0 |

B ve C arasında 36 eşleşmiş soruda 18 her ikisinde doğru, 18 her ikisinde yanlış ve sıfır discordant outcome vardır. A ile B arasında A-only 4, B-only 2; A ile C arasında A-only 4, C-only 2 fark vardır. Bu sonuç, frozen XGB seçicinin cevap düzeyinde gözlenen bir avantaj sağlamadığını gösterir. Bu nedenle XGB tezde varsayılan yapılmamıştır.

## 4.8. MCP ve Ürünleşme Bulguları

Tez kapsamında geliştirilen MCP katmanı, TokenPack'in ajanlar tarafından yerel çalışma alanında kullanılmasını sağlar. Yapılan mühendislik kontrolleri şu bulguları vermiştir:

- `pack_context` varsayılan olarak kompakt cevap döndürür; markdown içeriğini doğrudan göndermek yerine artefakt yolu ve token metrikleri verir.
- `read_packed_context` ile büyük artefaktlar dilimlenerek okunabilir.
- `source="."` gibi çalışma alanı kökü durumlarında çıktı yolu çalışma alanı dışına taşmaz; `.tokenpack/out/` altına yazılır.
- `production` ve `paper-180` profilleri metadata'da raporlanır; `rendered_context_tokens` ve `estimated_prompt_tokens` alanları token muhasebesini görünür kılar.
- Tam test suite 260 test ile geçmiştir.

## 4.9. Bulguların Özeti

- Sentetik deneylerde DP optimum verir ancak büyük durum uzaylarında pratik değildir; değer yoğunluklu açgözlü seçim çok hızlı ve optimuma çok yakındır.
- Parçalama ve değer fonksiyonu, çözücü seçiminden bağımsız olarak sonucu güçlü biçimde etkiler.
- QASPER'da budget-top-k, mevcut değer fonksiyonu altında en güçlü pratik seçicidir; knapsack rekabetçi ama evrensel üstün değildir.
- Yaklaşık aynı tasarrufta seçim öncelikli TokenPack, LLMLingua-2'ye göre daha yüksek sözlüksel kanıt koruması sağlar.
- 83-case pilotta TokenPack 37/83 ile en yüksek doğruluğu elde eder; ancak örneklem küçüktür.
- 180-case ana deneyde TokenPack 72/180 ile tam bağlama yakın kalırken %44,35 context tasarrufu sağlar; production RAG'a karşı +6,67 puanlık fark Holm sonrası p=0,0869'dur.
- 36-case XGB deneyi cevap düzeyinde avantaj göstermez; XGB varsayılan yapılmaz.

[[PAGEBREAK]]

# 5. TARTIŞMA

## 5.1. Ana Bulguların Yorumu

Bu tezin en güçlü sonucu, bütçe kısıtlı bağlam seçiminin ölçülebilir ve yönetilebilir bir optimizasyon problemi olduğudur. Sentetik deneyler, knapsack çözücülerinin davranışını net biçimde gösterir: kesin yöntem optimum verir, ancak durum uzayı büyüdükçe maliyeti artar; değer yoğunluklu açgözlü seçim ise çok daha hızlı olurken optimuma çok yakın kalır. Bu, gerçek sistemlerde her zaman kesin çözücü kullanmanın gerekli olmadığını, ancak çözücü kalitesinin de göz ardı edilmemesi gerektiğini gösterir.

LLM uygulama tarafında sonuç daha nüanslıdır. 180-case deneyde TokenPack, tam bağlama nokta tahmininde çok yakın kalırken context maliyetini yaklaşık %44 azaltmıştır. Bu, tezin ana pratik iddiasını destekler: bağlam seçimi, tam bağlamdan vazgeçmeden maliyeti düşürmenin uygulanabilir bir yoludur. Ancak production RAG'a karşı gözlenen +6,67 puanlık fark, Holm düzeltmesi sonrası istatistiksel olarak anlamlı değildir. Bu nedenle tez, "TokenPack RAG'dan üstündür" demez; "TokenPack, RAG'a göre umut verici bir nokta tahmini avantajı gösterir, ancak bu daha büyük bir örneklemle doğrulanmalıdır" der.

## 5.2. Neden Knapsack Hâlâ Anlamlı?

QASPER sonuçları, knapsack'ın mevcut değer fonksiyonu altında evrensel olarak en iyi seçici olmadığını göstermiştir. Bu, knapsack soyutlamasının gereksiz olduğu anlamına gelmez. Knapsack, problemi doğru kavramsal çerçeveye oturtur: kapasite, ağırlık, değer ve seçim değişkeni açıkça tanımlanır. Bu çerçeve, farklı çözücüleri ve farklı değer fonksiyonlarını ayrı ayrı değerlendirmeyi mümkün kılar.

Ayrıca knapsack, bütçe kısıtlı seçimin neden top-k'dan farklı olduğunu açıklar. Top-k, token uzunluğunu hesaba katmaz; knapsack ise token ağırlığını doğrudan kısıt olarak ele alır. Bu nedenle knapsack, özellikle heterojen parça uzunluklarında ve sıkı bütçelerde anlamlı bir alternatiftir. Ancak knapsack'ın başarısı, büyük ölçüde değer fonksiyonunun kalitesine bağlıdır. Değer fonksiyonu zayıfsa, daha iyi çözücü daha iyi sonuç garanti etmez.

## 5.3. Seçim mi Sıkıştırma mı?

QASPER sıkıştırma karşılaştırması, seçim ve sıkıştırmanın farklı problemleri çözdüğünü göstermiştir. Yaklaşık aynı tasarruf düzeyinde seçim öncelikli TokenPack, LLMLingua-2'ye göre daha yüksek sözlüksel kanıt koruması sağlamıştır. Bu, hangi bilginin bağlama gireceğini seçmenin, seçilmiş metni token düzeyinde kısaltmaktan farklı bir işlem olduğunu gösterir.

Bununla birlikte sıkıştırma gereksiz değildir. TokenPack + LLMLingua-2 zinciri %58,4 tasarrufta 0,851 kanıt koruması sağlamıştır; bu, yalnızca LLMLingua-2'nin %50,6 tasarrufta 0,713 korumasından daha iyidir. Bu nedenle en doğru yaklaşım, seçim ve sıkıştırmayı birbirinin alternatifi değil, tamamlayıcısı olarak görmektir. Önce kanıt değeri yüksek parçalar seçilmeli, sonra daha agresif tasarruf gerekiyorsa sıkıştırma uygulanmalıdır.

## 5.4. İstatistiksel Belirsizlik ve İddia Sınırı

180-case deney, 83-case pilota göre daha büyük ve daha güçlü bir kanıttır; ancak yine de tek bir örneklemdir. TokenPack ile tam bağlam arasındaki -1,11 puanlık fark, eşdeğerlik kanıtı değildir. Non-inferiority iddiası için önceden tanımlanmış bir marj ve yeterli örneklem gerekir. Benzer şekilde production RAG'a karşı +6,67 puanlık fark, Holm düzeltmesi sonrası anlamlı değildir. Bu nedenle tez, sonuçları "verimlilik + parity" çerçevesinde sunar; "istatistiksel üstünlük" iddiasında bulunmaz.

Bu sınır, tezin değerini azaltmaz. Aksine, küçük örneklemlerde aşırı iddialı sonuçlar üretmek yerine belirsizliği açıkça raporlamak, mühendislik ve bilimsel açıdan daha savunulabilir bir tutumdur.

## 5.5. Geçerlilik Tehditleri

### 5.5.1. İç Geçerlilik

Farklı deneylerde kullanılan modeller, prompt şablonları ve bütçe tanımları değişebilir. Bu tezde 180-case deneyi için çözümlenmiş konfigürasyon `task_report.json` içinde kayıtlıdır ve `paper-180` profili bu konfigürasyonla eşleşir. Yine de gelecekteki çalışmalar, aynı profil ve aynı prompt şablonuyla daha büyük örneklemlerde doğrulama yapmalıdır.

### 5.5.2. Dış Geçerlilik

180-case örneklem, 8k-100k token aralığına ve official short/medium etiketlerine sınırlıdır. Official long case'ler dışlanmıştır. Bu nedenle sonuçlar LongBench-v2'nin tamamına veya tüm uzun bağlam uygulamalarına genellenmemelidir. QASPER sonuçları da bilimsel makale alanına özgüdür.

### 5.5.3. Yapı Geçerliliği

QASPER'da kullanılan sözlüksel kanıt kapsaması, anlamsal kanıt korumasının tam karşılığı değildir. Coverage ≥ 0,80 eşiği de tam kanıt anlamına gelmez. LongBench doğruluğu ise çoktan seçmeli cevap doğruluğudur; açık uçlu cevap kalitesini ölçmez. Bu nedenle farklı ölçütlerin farklı şeyleri ölçtüğü unutulmamalıdır.

### 5.5.4. Sonuç Geçerliliği

Küçük örneklemlerde istatistiksel güç sınırlıdır. 83-case ve 36-case sonuçları hipotez üretici niteliktedir. 180-case sonucu daha güçlüdür ancak yine de tek bir çalıştırma ve tek bir model ailesiyle sınırlıdır. Gelecekte farklı modeller, farklı prompt'lar ve insan değerlendirmesi ile sonuçlar genişletilmelidir.

## 5.6. Mühendislik Dersleri

Bu proje, araştırma kodunun üretim kullanımına yaklaşırken ortaya çıkan birkaç mühendislik dersini görünür kılmıştır:

- Varsayılanlar sessizce değiştirilmemelidir. `production` ve `paper-180` gibi açık profiller, araştırma sonuçları ile üretim davranışını ayırır.
- Çıktı yolu gibi güvenlik sınırları, yalnızca açıkça verilen yollarda değil, çıkarılan yollarda da kontrol edilmelidir.
- Büyük artefaktları doğrudan MCP cevabına gömmek yerine kompakt metadata ve dilimlenebilir okuma sunmak gerekir.
- Token muhasebesi görünür olmalıdır: seçilen token, render edilen context token'ı ve tahmini prompt token'ı ayrı raporlanmalıdır.
- Araştırma sonuçları ile üretim varsayılanları arasındaki fark dokümante edilmelidir; aksi halde aynı sayıların farklı konfigürasyonlardan geldiği sanılabilir.

[[PAGEBREAK]]

# 6. SONUÇ VE ÖNERİLER

## 6.1. Sonuç

Bu tez, 0/1 Sırt Çantası Problemini klasik algoritma analizi ile LLM bağlam penceresi seçimi arasında bir köprü olarak ele almıştır. Sentetik deneyler, kesin dinamik programlamanın optimum verdiğini ancak durum uzayı büyüdükçe pratik olmaktan çıktığını; değer yoğunluklu açgözlü seçimin ise çok daha hızlı olurken optimuma çok yakın kaldığını göstermiştir. Bu sonuç, bütçe kısıtlı seçimde her zaman en pahalı çözücüyü kullanmanın gerekli olmadığını, ancak değer fonksiyonunun kalitesinin belirleyici olduğunu ortaya koymuştur.

Uygulama tarafında TokenPack işlem hattı, yapı farkındalıklı parçalama, evidence-hybrid skorlama ve bütçe denetimli seçim ile uzun belgeleri daha küçük fakat kanıt yoğun bağlamlara dönüştürmüştür. QASPER deneyleri, seçim öncelikli yaklaşımın yaklaşık aynı tasarrufta LLMLingua-2'ye göre daha yüksek sözlüksel kanıt koruması sağladığını göstermiştir. LongBench-v2 83-case pilotunda TokenPack 37/83 ile en yüksek doğruluğu elde etmiştir. 180-case ana deneyde TokenPack 72/180 doğru cevaba ulaşırken tam bağlam 74/180 ve production RAG 60/180 düzeyinde kalmıştır; TokenPack context token'larında %44,35 tasarruf sağlamıştır. Production RAG'a karşı +6,67 puanlık fark Holm düzeltmesi sonrası p=0,0869 olduğundan bu bulgu istatistiksel olarak kanıtlanmış üstünlük değil, umut verici bir eğilimdir.

Tezin nihai iddiası verimlilik ve parity iddiasıdır: TokenPack, tam bağlama yakın nokta tahmini doğruluğu korurken bağlam maliyetini belirgin biçimde azaltmaktadır. Knapsack soyutlaması bu seçimi analiz etmek için güçlü bir çerçeve sunar; ancak knapsack tabanlı seçicinin evrensel olarak en iyi RAG kuralı olduğu iddia edilmemektedir.

## 6.2. Katkıların Özeti

- 0/1 Sırt Çantası Problemi için kesin ve sezgisel algoritmaların eşleşmiş sentetik karşılaştırması.
- LLM bağlam seçiminin knapsack modeline dönüştürülmesi ve bu modelin TokenPack işlem hattında uygulanması.
- Yapı farkındalıklı parçalama ve evidence-hybrid skorlamanın ablasyonlarla değerlendirilmesi.
- QASPER üzerinde seçim ve sıkıştırma yaklaşımlarının kanıt koruma açısından karşılaştırılması.
- LongBench-v2 83-case ve 180-case deneyleriyle uçtan uca cevap doğruluğu ve token verimliliği analizi.
- 36-case XGB deneyiyle öğrenilmiş seçicinin cevap düzeyinde avantaj sağlamadığının gösterilmesi.
- `production` ve `paper-180` profilleri, güvenli MCP çıktı yolu ve kompakt MCP cevabı gibi üretim mühendisliği katkıları.

## 6.3. Gelecek Çalışmalar

- Daha büyük ve çok modelli LongBench-v2 örneklemleriyle 180-case sonucunun doğrulanması.
- Non-inferiority marjı önceden tanımlanmış bir eşdeğerlik çalışması.
- Evidence-hybrid katsayılarının held-out veri üzerinde kalibre edilmesi veya öğrenilmesi.
- Farklı parçalama stratejileri ve chunk boyutları için duyarlılık analizi.
- Full LongLLMLingua token-level sıkıştırma ve diğer prompt compression aileleriyle karşılaştırma.
- KV-cache budama ve dikkat seyreltme yöntemleriyle karşılaştırma.
- İnsan değerlendirmesiyle cevap kalitesi ve kanıt yeterliliği analizi.
- Farklı diller ve farklı belge türleri üzerinde genellenebilirlik testi.
- MCP ve ajan entegrasyonunda daha geniş kullanılabilirlik ve güvenlik testleri.

## 6.4. Kapanış

TokenPack, bir optimizasyon problemini gerçek bir yazılım mühendisliği problemine bağlayan bir artefakt olarak ortaya çıkmıştır. Tez, knapsack'ın yalnızca teorik bir problem olmadığını, bütçe kısıtlı bağlam seçiminde açıklayıcı ve uygulanabilir bir çerçeve sunduğunu göstermiştir. Aynı zamanda, daha iyi bir çözücünün tek başına yeterli olmadığını; değer fonksiyonu, parçalama ve değerlendirme tasarımının en az çözücü kadar önemli olduğunu ortaya koymuştur. Bu denge, tezin hem algoritmik hem de mühendislik açısından en öğretici yönüdür.

[[PAGEBREAK]]

# KAYNAKLAR

Ahmed, A., Di, S., Cappello, F., Liu, Z., Han, J., ve Anwar, A. (2025). Systematic evaluation of optimization techniques for long-context language models.

Bai, Y., ve ark. (2024). LongBench v2: Towards deeper understanding and reasoning on realistic long-context multitasks.

Cacchiani, V., Iori, M., Locatelli, A., ve Martello, S. (2022). Knapsack problems: An overview of recent advances. Part II: Multiple, multidimensional, and quadratic knapsack problems. *European Journal of Operational Research*.

Chen, S., Wong, S., Chen, L., ve Tian, Y. (2023). Extending context window of large language models via positional interpolation.

Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., ve Gardner, M. (2021). A dataset of information-seeking questions and answers anchored in research papers. *Proceedings of NAACL-HLT 2021*.

Ding, Y., Zhang, L., Zhang, C., Xu, Y., Shang, N., Xu, J., Yang, F., ve Yang, M. (2024). LongRoPE: Extending LLM context window beyond 2 million tokens.

Duchnowski, A., Pavlick, E., ve Koller, A. (2025). A knapsack by any other name: Presentation impacts LLM performance on NP-hard problems. *Findings of EMNLP 2025*.

Günther, M., Mohr, I., Williams, D. J., Wang, B., ve Xiao, H. (2024). Late chunking: Contextual chunk embeddings using long-context embedding models.

Hirao, T., Yoshida, Y., Nishino, M., Yasuda, N., ve Nagata, M. (2013). Single-document summarization as a tree knapsack problem. *Proceedings of EMNLP 2013*.

Jiang, H., Wu, Q., Lin, C.-Y., Yang, Y., ve Qiu, L. (2023). LLMLingua: Compressing prompts for accelerated inference of large language models.

Jiang, H., Wu, Q., Luo, X., Li, D., Lin, C.-Y., Yang, Y., ve Qiu, L. (2024). LongLLMLingua: Accelerating and enhancing LLMs in long context scenarios via prompt compression. *Proceedings of ACL 2024*.

Karp, R. M. (1972). Reducibility among combinatorial problems. In *Complexity of Computer Computations* (pp. 85-103). Plenum Press.

Lewis, P., Perez, E., Piktus, A., ve ark. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, 33.

Li, X., Cao, Y., Ma, Y., ve Sun, A. (2024). Long context vs. RAG for LLMs: An evaluation and revisits.

Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A. F., Ye, H., Cai, T., Lewis, P., ve Chen, D. (2024). SnapKV: LLM knows what you are looking for before generation.

Luo, K., Liu, Z., Xiao, S., ve Liu, K. (2024). Landmark embedding: A chunking-free embedding method for retrieval augmented long-context large language models. *Proceedings of ACL 2024*.

Lust, T., ve Teghem, J. (2010). The multiobjective multidimensional knapsack problem: A survey and a new approach. *International Transactions in Operational Research*.

Martello, S., ve Toth, P. (1990). *Knapsack Problems: Algorithms and Computer Implementations*. Wiley.

Packer, C., Fang, V., Patil, S. G., Lin, K., Wooders, S., ve Gonzalez, J. (2023). MemGPT: Towards LLMs as operating systems.

Pan, Z., Wu, Q., Jiang, H., Xia, M., Luo, X., Zhang, J., Lin, Q., Rühle, V., Yang, Y., Lin, C.-Y., Zhao, H. V., Qiu, L., ve Zhang, D. (2024). LLMLingua-2: Data distillation for efficient and faithful task-agnostic prompt compression.

Paulsen, N. (2025). Context is what you need: The maximum effective context window for real world limits of LLMs.

Pilault, J., Li, R., Subramanian, S., ve Pal, C. (2022). Factorizing content and budget decisions in abstractive summarization of long documents.

Ratner, N., Levine, Y., Belinkov, Y., Ram, O., Magar, I., Abend, O., Karpas, E., Shashua, A., Leyton-Brown, K., ve Shoham, Y. (2023). Parallel context windows for large language models. *Proceedings of ACL 2023*.

Reimers, N., ve Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using siamese BERT-networks. *Proceedings of EMNLP-IJCNLP 2019*.

Sentence Transformers. (2024). all-MiniLM-L6-v2 [Model card].

Shaukat, M. A., Adnan, M., ve Kuhn, C. C. N. (2026). A systematic investigation of document chunking strategies and embedding sensitivity.

Szkaliczki, T. (2025). Solution methods for the multiple-choice knapsack problem and their applications.

Tang, J., Zhao, Y., Zhu, K., Xiao, G., Kasikci, B., ve Han, S. (2024). Quest: Query-aware sparsity for efficient long-context LLM inference.

Verma, S., Pant, M., ve Snasel, V. (2021). A comprehensive review on NSGA-II for multi-objective combinatorial optimization problems. *IEEE Access*.

Verma, P. (2025). S2 chunking: A hybrid framework for document segmentation through integrated spatial and semantic analysis.

Xu, P., Ping, W., Wu, X., McAfee, L. C., Zhu, C., Liu, Z., Subramanian, S., Bakhturina, E., Shoeybi, M., ve Catanzaro, B. (2023). Retrieval meets long context large language models.

Zhu, D., Yang, N., Wang, L., Song, Y., Wu, W., Wei, F., ve Li, S. (2023). PoSE: Efficient context window extension of LLMs via positional skip-wise training.

Zuo, Y., Wei, S., Zhang, C., Liu, Z., Lu, W., ve Song, D. (2025). WindowKV: Task-adaptive group-wise KV cache window selection for efficient LLM inference.

[[PAGEBREAK]]

# EKLER

## Ek A. Profil Tanımları

| Parametre | `production` | `paper-180` |
|---|---|---|
| Chunk hedefi | 250 | 650 |
| Chunk alt sınırı | 40 | 120 |
| Chunk üst sınırı | 320 | 900 |
| Aday havuzu | 250 | 300 |
| Bağlam sırası | source | score |
| Chunking | structure-aware | structure-aware |
| Scoring | evidence-hybrid | evidence-hybrid |
| Selector | budget-top-k | budget-top-k |
| Budget ratio | 0,50 | 0,50 |
| Compression | none | none |

## Ek B. MCP Demo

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

## Ek C. Kanıt Dosyaları

- `submission/results/longbench_v2_a100_180_20261021/PHASE47_LONGBENCH_180_ANALYSIS.md`
- `submission/results/longbench_v2_a100_180_20261021/task_report.json`
- `submission/results/metric_v2/canonical/readout.md`
- `longbench_subset36_results_142519/evaluation.md`
- `frozen_pipeline/reports/PHASE28_REPORT_TR.md`
- `docs/audit/2026-09-16-inceleme-ve-iyilestirme-plani.md`
- `docs/closure/2026-12-02-thesis-kapanis-notu.md`

## Ek D. Test ve Tekrarlanabilirlik

- Tam test suite: `python -m pytest -q` → 260 passed.
- MCP profil ve containment testleri: `tests/test_core.py`, `tests/test_coverage_boost.py`.
- Demo smoke test: `paper-180` profili ile `pack_context` ve `read_packed_context` doğrulanmıştır.
- Kod durumu: `thesis-final` etiketi.
