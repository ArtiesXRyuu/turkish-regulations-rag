# PART 10 Türkçe RAG benchmark raporu

## A–D. Sonuç, başlangıç doğrulaması ve ortam

Önerilen araştırma profili **D-shallow**. Kilitli ölçümde Recall@10 97.5 % (39/40), tam doğru yanıt 7.5 % (3/40), çekimserlik duyarlılığı 95.0 % (19/20). Sonuçlar kurgusal veri üzerinde geçici ölçümlerdir. Bağımsız insan incelemesi bekliyor.

Özel depoda PR #7 birleştirilmiş, `5709885` ana dalın geçmişinde doğrulanmış ve PART 10, `063cdf0` üzerinden açılmıştır. Paket sürümü `0.8.0.dev0` iken başlayıp `0.9.0.dev0` geliştirme sürümüne güncellendi. PART 09’un dosya sistemi yalıtımı ve geçmiş erişim belirtecinin iptaline ilişkin açık ölçütleri sürüm kapısını bloke ediyor. [Geçiş kaydı](conditional-transition.json)

Ölçümde x86_64 Linux, CPU kotası iki çekirdek eşdeğeri, 8 GiB cgroup bellek sınırı ve Python 3.12.14 kullanıldı. Torch `2.15.0+cpu`, Transformers `5.25.0`, FAISS `1.16.0`. Dört model için yeni ağ aktarımı 3.26 GiB oldu. [Ortam](environment.json) · [Model envanteri](model-artifact-manifest.json)

## E–I. Yöntem, belge içeriği ve bağımsızlık

34 belge sürümü 32 aileye ait. 19 TXT, 6 PDF, 5 DOCX ve 4 XLSX dosyası ayrıştırıldı. 20,020 karakter, 78 madde konumu ve 4 tablo kaydedildi. Ölçüm tarihinde 28 belge aktif, 6 belge aktif aday havuzunun dışındaydı. Zamansal veya çatışmalı kontrol için 10 belge kullanıldı. [Korpus](corpus-manifest.json)

Her bölüm 60 soru içeriyor. Onar soru doğrudan, Türkçe yeniden ifade, çoklu kanıt ve koşul/istisna sınıflarında. Sekizer soru desteksiz ve zaman/sürüm çatışması, dörder soru yönerge kontrollerinde. Her bölümde 40 cevaplanabilir, 20 çekimserlik gerektiren soru var. Soru kimliği, belge ailesi, normalleştirilmiş soru metni ve kanıt önerme metninde birebir bölüm çakışması sıfır. En yüksek çapraz sözcük Jaccard değeri 0.188. Ortak mevzuat yapıları ve aynı yazarın iki bölümü hazırlaması bağımsızlık ve dış geçerliliği sınırlar. [Bölme denetimi](split-audit.json)

Altın kanıtlar gerçek ayrıştırıcı çıktısına bağlı. Her bölümde 50 zorunlu kanıt aralığı var. Üretim sırasında kaynak ve soru metni okunuyor, rubrik sonradan puanlayıcıya veriliyor. İnsan incelemesinde belge sürümü, koşul, istisna, süre birimi ve rol doğrulanmalı. İki bölüm için inceleme sayfası hazır. [Etiket doğrulaması](annotation-validation.json) · [İnsan incelemesi](human-review-status.json)

## J–Q. Tarihsel profil, model ve geliştirme ablasyonu

A, 500 karakterlik ve 50 karakter örtüşmeli bölme, dosya başlığı öneki, Türkçe BERT, BM25, FAISS ve 0,7/0,3 ağırlıklarını kullanır. A4 tarihsel dört aday sınırını korur. A, Recall@10 karşılaştırması için kol başına on aday kullanır. Özgün havuzlama, bağımlılıklar ve kesin birleştirme ayarları bilinmediği için bugünkü sabit adapterler ve ağırlıklı RRF kullanıldı. Eşlenmiş üretimde tüm profiller aynı Qwen3-0.6B modeli ve bağımsız kanıt doğrulamasını kullandı. [Tarihsel profil](historical-baseline-reconstruction.json)

Geliştirmede yoğun Türkçe BERT Recall@10 87.5%, Qwen3 embedding 100.0% sağladı. Kodlama medyanı yaklaşık 52,0 ms ve 424,7 ms, ayrı indeks yapımı 5,0 s ve 36,3 s oldu. Geliştirmede tarihsel karakter profili A 91.2%, madde profili D 95.0%, sabit token penceresi 92.5%, üst-alt yaklaşımı 93.8% Recall@10 verdi. D-shallow 100.0% ve 40/40 tam kanıt kapsamasına ulaştı. [Geliştirme sıralamaları](development/retrieval.csv) · [Geliştirme kaynak ölçümleri](development/performance.csv)

BGE ve D aynı 60 geliştirme aday havuzunu kullandı. BGE ortalama nDCG@10’u 0.803 değerinden 0.908 değerine çıkardı. Uçtan uca arama medyanı 4750 ms ve BGE’nin tek başına medyanı 4682 ms oldu. 500 ms ek gecikme hedefi nedeniyle E araştırma karşılaştırması olarak kaldı. [Geliştirme BGE eşlemesi](development/summary.json)

Tarihsel 06.7 kontrolünde 7/26 ve 06.8 kontrolünde 30/40 destekli yanıt, PART 07’nin yeni kontrolünde 23/24 sonuç ayrı deneylere ait. Çekim ekleri, özne ve yetkili birim ayrımı, iş günü ile takvim günü, kapsam ve maddeler arası bağlarda görülen sorunlar korundu. Geliştirme sonuçlarında başlıca dar boğaz sıralama sonrasında uygun kanıtın seçimi ve doğrulama katmanına aktarımıydı. [Tarihsel hata incelemesi](historical-root-cause.json)

D-shallow, D ile aynı BERT/BM25 ailesinde aday derinliğini sekize indirdi. Geliştirmede Recall@10 %95’ten %100’e ve çekimserlik 19/20’den 20/20’ye çıktı. Tam doğru yanıt iki profilde 4/40 kaldı. Üretim p95’i 6.276 ms’den 5.114 ms’ye indi. Uyumlu indeksler aynı oturumda kullanıldı. Aynı üretim isteği ve BGE girdi kimliği dışında sonuç yeniden kullanımı yapılmadı. [Seçim ve optimizasyon](development-optimization.json)

## R–AA. Kilitli ölçüm, doğruluk ve performans

Dondurulan uygulama commit’i `8b1fbbbac41d400f8354667d9814e8737e8f8dac`. Dondurma kaydı veri, kod, model ve yapılandırma SHA-256 özetlerini içeriyor. Araştırma gecikme bütçesi arama p95 için 200 ms, uçtan uca p95 için 8.000 ms ve ek BGE medyanı için 500 ms. Profil seçimi kilitli sonuçlar hesaplanmadan tamamlandı. [Dondurma](final-freeze.json)

| Profil | Recall@10 | MRR@10 | nDCG@10 | Tam doğru | Atıf desteği | p50 ms | p95 ms | Üretim işçisi RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 82.5% | 0.775 | 0.653 | 7.5% (3/40) | 100.0% (3/3) | 286.9 | 4,847.1 | 2,009.3 |
| A4 | 92.5% | 0.767 | 0.682 | — | — | — | — | — |
| B | 85.0% | 0.667 | 0.585 | 7.5% (3/40) | 100.0% (3/3) | 196.1 | 4,000.3 | 2,014.4 |
| B-qwen | 100.0% | 0.954 | 0.844 | — | — | — | — | — |
| C | 95.0% | 0.879 | 0.782 | 7.5% (3/40) | 100.0% (3/3) | 124.3 | 4,311.7 | 2,066.8 |
| D | 97.5% | 0.835 | 0.775 | 7.5% (3/40) | 100.0% (3/3) | 205.5 | 4,731.1 | 2,073.4 |
| E | 97.5% | 0.975 | 0.874 | 7.5% (3/40) | 100.0% (3/3) | 226.6 | 4,450.4 | 1,959.7 |
| D-shallow | 97.5% | 0.830 | 0.769 | 7.5% (3/40) | 100.0% (3/3) | 217.2 | 4,860.2 | 2,010.1 |

p50/p95, aynı model yanıtı yeniden kullanılmış isteklerin dışındaki uçtan uca ölçümlerdir. E üretiminde aynı dondurulmuş sorgu ve aday dizisi için daha önce ölçülmüş BGE skorları yeniden kullanılır. E’nin taze BGE maliyeti ayrı arama deneyindedir. RSS, ölçülebildiği yerde ana süreç ile işçi için ayrı kaydedildi. Tablo sütunu üretim işçisinin gözlenen en yüksek RSS değerini verir. Model, ayrıştırma, indeks kurma ve doğal FAISS ölçümlerinin sınırları makine okunabilir tablolarda yer alır. [Kilitli arama](locked-test/retrieval.csv) · [Üretim](locked-test/generation.csv) · [Performans](locked-test/performance.csv)

Seçilen profilde çekimserlik duyarlılığı için %95 Wilson aralığı [76.4%, 99.1%], tam doğru yanıt için [2.6%, 19.9%], atıf desteği için [43.9%, 100.0%]. Tarihsel A ile seçilen profilin makro Recall@10 karşılaştırması 40 cevaplanabilir soru üzerinden eşlendi. Fark +15.0 yüzde puandı. %95 eşlenmiş bootstrap aralığı +5.0 ile +27.5 yüzde puandı. Göreli değişim +18.2%. Tam doğruluk farkı +0.0 yüzde puandı. Bootstrap aralığı +0.0 ile +0.0 yüzde puandı. Küçük sınıf örnekleri ve aynı belge ailesindeki sorular belirsizliği artırır. [İstatistikler](statistical-analysis.json)

| Sınıf | Soru | Tam doğru veya kasıtlı çekimser | Beklenen durumla eşleşen |
| --- | --- | --- | --- |
| Doğrudan | 10 | 2 | 2 |
| Türkçe yeniden ifade | 10 | 0 | 0 |
| Çoklu kanıt | 10 | 0 | 0 |
| Koşul ve istisna | 10 | 1 | 1 |
| Korpus dışı veya desteksiz | 8 | 7 | 7 |
| Zaman ve belge çatışması | 8 | 8 | 4 |
| Belge ve soru yönergesi | 4 | 4 | 4 |

Seçilen profilin birim bazında Recall@10 sonucu 98.0 % (49/50), tam kanıt kümesi kapsaması 97.5 % (39/40), üretime sürümüyle aktarılan tam kanıt 15.0 % (6/40). Arama p95 değeri 77.7 ms. D ve E için aynı aday havuzu sayısı 60/60, BGE’nin kilitli deneyde taze ek medyanı 4,576.6 ms.

## AB–AC. Başarısızlıklar ve kalite hedefleri

| Ölçüt | Eşik | Geliştirme | Kilitli test | Durum |
| --- | --- | --- | --- | --- |
| Recall@10 | ≥ %90 | 100.0 % (40/40) | 97.5 % (39/40) | PASS |
| Atıf desteği | ≥ %95 | 100.0 % (4/4) | 100.0 % (3/3) | PASS |
| Çekimserlik duyarlılığı | ≥ %90 | 100.0 % (20/20) | 95.0 % (19/20) | PASS |
| Desteksiz iddia, üst sınır | ≤ %5 | 0.0 % (0/4) | 0.0 % (0/3) | PASS |
| Tam doğru yanıt | Raporlanır | 10.0 % (4/40) | 7.5 % (3/40) | REPORTED |
| Kabul edilen uydurma veya yetkisiz atıf | 0 | 0.0 % (0/4) | 0.0 % (0/3) | PASS |
| Kaynak uygunluğu ihlali | 0 | 0 / 720 sorgu | 0 / 480 sorgu | PASS |

Seçilen profildeki başarısızlık aşamaları `evidence_selection_or_context` 33, `generation_or_factual_gate` 4, `retrieval` 1, `abstention_status` 4. Beklenen negatif durumla birebir eşleşme 75.0 % (15/20). Bir sorunun yararlı ve kasıtlı çekimserliği, kesin durum kodunu doğru belirlemesinden ayrı ölçüldü. Kapsam veya çıktı sınırından reddedilen sonuçlara çekimserlik başarısı verilmedi. Kaynağı doğrulanmış fakat soru rubriğiyle uyumu belirlenemeyen iddialar çözümsüz olarak paydada kaldı. [Başarısız vaka listesi](locked-test/failures.csv) · [Atıf ve iddialar](citation-and-claim-evaluation.json) · [Çekimserlik matrisi](abstention-evaluation.json)

Dört sayısal hedef geçici nokta tahminleriyle karşılandı. Atıf desteği ve desteksiz iddia oranı üç yayımlanmış iddiaya dayanıyor. %80 geliştirme amaçlı tam doğruluk düzeyine erişilemedi. Kilitli testte altı profil de 3/40 tam doğru yanıt verdi.

Aşağıdaki vaka örnekleri kurgusaldır.

- **Doğru tek kaynak, l-017, D-shallow, kilitli test.** Öğrenim belgesi doğrulama yanıtını hangi servis gönderir? Yanıt olarak “MADDE 1 — Görev ve kapsam — Öğrenim belgesi doğrulama yanıtını Kurumsal Yazışma Servisi gönderir. [E1]” kaydedildi.
- **Doğru yeniden ifade.** Tamamlanan profillerde bu sınıfta başarı örneği gözlenmedi.
- **Doğru çoklu kanıt.** Tamamlanan profillerde bu sınıfta başarı örneği gözlenmedi.
- **Doğru koşul veya istisna, l-024, D-shallow, kilitli test.** Geçici erişilebilirlik düzenlemesi için kalıcı tanı belgesi zorunlu mudur? Yanıt olarak “MADDE 4 — Özel hâl — Geçici erişilebilirlik düzenlemesi için kalıcı tanı belgesi zorunlu değildir. [E1]” kaydedildi.
- **Doğru çekimserlik, l-041, D-shallow, kilitli test.** Mezuniyet işlemlerinde diploma kargosu için uluslararası gönderim ücreti nedir? Yanıt olarak “Mevcut kaynaklar sorunun tamamını güvenilir biçimde yanıtlamak için yeterli bilgi içermiyor.” kaydedildi.
- **Zor başarısızlık, l-003, D-shallow, kilitli test.** Mezuniyet ilişik kesme yazısını düzenleyen yer ile diploma kayıt hatasının bildirim süresi nedir? Yanıt olarak “Mevcut kaynaklar sorunun tamamını güvenilir biçimde yanıtlamak için yeterli bilgi içermiyor.” kaydedildi. Aşama `evidence_selection_or_context`, uygulama nedeni `NO_RELEVANT_ELIGIBLE_UNITS`.

## AD–AG. Regresyon, güvenlik ve kabul

Yerel modelden bağımsız sözleşmelerde 135 geçti ve 0 başarısız oldu. Kullanılan dört model için 4 gerçek test geçti ve 0 başarısız oldu. Bu aşamada NLI tekrar indirilmedi; önceki beş modelin test kanıtı önceki aşamadan korunuyor. [Regresyon kaydı](regression-test-summary.json)

Üretim ve BGE Linux seccomp ile ağ erişimi kapalı işçilerde çalıştı. Embedding altyapısı doğrulanmış yerel safetensors ve çevrimdışı bayraklar kullandı. Gerçek öğrenci kaydı, özel üniversite evrakı ve harici çıkarım kullanılmadı. P09-21 ve P09-27 açık. Model önbelleği için 2 GiB boş disk sağlamak amacıyla önceki aşamanın geçici temiz kurulum sanal ortamı kaldırıldı. [Güvenlik kaydı](security-verification.json)

| Kriter | Durum | Gerekçe |
| --- | --- | --- |
| E01 | BLOCKED | Geçici kilitli değerlendirme mevcut. Bağımsız insan doğrulaması bekliyor. |
| E02 | PASS | Tarihsel ve modern profiller aynı koşullarda çalıştırıldı. |
| E03 | PASS | Ölçümün tamamlanması ve hedefe ulaşılması ayrı değerlendirildi. |

| Ölçüt | Durum | Gözlem |
| --- | --- | --- |
| P10-01 | PASS | Özel depo, PR #7 ve PART 09 commit soyu doğrulandı. |
| P10-02 | PASS | Ölçütler, deney bütçesi ve geliştirme seçimi belgelendi. |
| P10-03 | PASS | Dört dosya biçiminde 34 kurgusal belge ayrıştırıldı. |
| P10-04 | PASS | 120 Türkçe soru ve altın ölçüt kayda alındı. |
| P10-05 | PASS | 60/60 bölme ve ayrı belge aileleri doğrulandı. |
| P10-06 | PASS | Altın alıntılar, sürümler ve karakter aralıkları ayrıştırıcıyla eşlendi. |
| P10-07 | BLOCKED | Bağımsız insan incelemesi henüz yapılmadı. |
| P10-08 | PASS | Dosya özetleri, dondurma kimliği ve altın etiket ayrımı doğrulandı. |
| P10-09 | PASS | Elde hesaplanabilir sıralama, alıntı aralığı ve çekimserlik testleri geçti. |
| P10-10 | PASS | A ve A4, gerçek BERT/FAISS/BM25 ve belgelendirilmiş varsayımlarla ölçüldü. |
| P10-11 | PASS | Sabit makale parçalarında gerçek iki embedding profili karşılaştırıldı. |
| P10-12 | PASS | Sabit karakter, madde, token ve üst-alt parça stratejileri geliştirmede ölçüldü. |
| P10-13 | PASS | Yoğun arama. |
| P10-14 | PASS | BM25. |
| P10-15 | PASS | Hibrit RRF. |
| P10-16 | PASS | Gerçek BGE, D ile aynı aday havuzunda ölçüldü. |
| P10-17 | PASS | A, B, C, D, E ve seçilen ek profil için eşlenmiş yerel üretim. |
| P10-18 | PASS | Atıf kimliği, konum, destek ve bütünlük ayrı ölçüldü. |
| P10-19 | PASS | Yayımlanan iddialar ve çözümsüz destek payı ölçüldü. |
| P10-20 | PASS | Çekimserlik matrisi, duyarlılık ve kesinlik kaydedildi. |
| P10-21 | PASS | Tarihsel vakalar korundu ve belgelenmiş nedenler incelendi. |
| P10-22 | PASS | Geliştirmede sınırlı RRF/derinlik taraması, indeks ve kesin istek yeniden kullanımı. |
| P10-23 | PASS | Profil, commit, süre sınırları ve model kimlikleri donduruldu. |
| P10-24 | PASS | Dondurulmuş 60 soru değerlendirildi. |
| P10-25 | PASS | Wilson ve eşlenmiş bootstrap, paydalarıyla hesaplandı. |
| P10-26 | PASS | CPU süreleri, RSS, indeks ve tokenizer ölçümleri kaydedildi. |
| P10-27 | PASS | Soru bazında başarısızlık aşaması, neden ve beklenen durum kaydedildi. |
| P10-28 | PASS | Eşik başarımı ve ölçme bütünlüğü ayrı raporlandı. |
| P10-29 | PASS | Modelden bağımsız regresyonlar ve kullanılan modellerin gerçek sözleşmeleri. |
| P10-30 | PASS | Yeniden üretim komutları, dondurulmuş kanıtlar ve özel GitHub dalı. |

## AH–AL. Teslim, araştırma profili ve geçiş

Veri seti `data/evaluation/part-10` altında. Çalıştırma ve puanlama betikleri `scripts`, metrikler `src/rag_chatbot/evaluation`, doğrulama testleri `tests`, dondurulmuş düzen ve soru bazında kanıt `configs/benchmark-part-10.yaml` ve `evidence/benchmark` altında. Varsayılan uygulama ayarları dışında araştırma profili olarak BERT, madde tabanlı 500/50 bölme, 0,3/0,7 ağırlıklı RRF, sekiz aday, aynı kaynak doğrulaması ve yerel Qwen3 öneriliyor. [Yeniden üretim yöntemi](../../docs/benchmark-part-10.md)

**PART 11 geçiş değerlendirmesi CONDITIONAL.** Bu değerlendirme yalnızca mevcut araştırma sonuçlarının belgelenmesini ve sınırlı gösterim çalışmasının kullanıcı kararıyla ele alınmasını kapsar. Tam bilimsel doğrulama bağımsız insan incelemesini gerektirir. Sürüm ve üretim kullanımı kararları **BLOCKED**. Uygulanabilir sonraki araştırma, kaynak kapsamı ile rol eşlemesinde genel kurallar geliştirmeyi ve insan incelemesinden geçmiş yeni bir sürümle doğrulamayı gerektirir.

Dondurulmuş uygulama SHA `8b1fbbbac41d400f8354667d9814e8737e8f8dac`. GitHub’da doğrulanan deney sonuçları commit’i `72c7dd503c49ccc65f781daef06122d2b459e3b4`. [Taslak çalışma kaydı](https://github.com/ArtiesXRyuu/turkish-regulations-rag/pull/8)
