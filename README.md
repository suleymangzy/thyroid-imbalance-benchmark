# Allhypo: dengesiz veri deneyleri

UCI Thyroid Disease `allhypo` alt kümesinde, veri dengelemenin doğrulama
ortalama kesinliği (PR-AUC / average precision) üzerindeki etkisini inceler.
Veri indirilmez. Python 3.10 ve `requirements.txt` içindeki sürümler hedeflenir.

## Çalıştırma

`data/allhypo.data` ve `data/allhypo.test` dosyalarını yerel olarak bulundurun.
Bağımlılıkları etkin sanal ortama `python -m pip install -r requirements.txt`
ile yükledikten sonra:

```powershell
python run_all.py
```

Tam çalışma, CTGAN'ı her katmanda ve tüm geliştirme kümesinde CPU üzerinde
eğitir; uzun sürebilir. Akışın hızlı kontrolü için `python run_all.py --quick`
kullanılabilir. Hızlı mod iki katman, model başına tek aday, iki CTGAN epoch ve
100 bootstrap tekrarı kullanır; araştırma sonucu olarak raporlanmamalıdır.
Tam mod beş katman, 300 CTGAN epoch ve 1.000 bootstrap tekrarı kullanır.
İki mod aynı çıktı yollarını kullanır ve önceki sonuçları üzerine yazar; bu
nedenle farklı çalışmaları karşılaştırmadan önce sonuç klasörünü ayrı saklayın.

Çalışma başında `results/environment_info.json` Python, işletim sistemi, CPU,
kurulu bütün paketlerin sürümleri, tohum, iş parçacığı sayısı, mod ve girdi
dosyalarının SHA-256 değerleriyle oluşturulur. `SEED=42`, Python hash tohumu,
NumPy, sklearn, XGBoost, PyTorch ve CTGAN için kullanılır; CPU üzerinde tek iş
parçacığı ve PyTorch deterministik işlemleri tercih edilir. Tam sayısal
tekrarlanabilirlik için aynı veri, Python/paket sürümleri, işletim sistemi ve
CPU/nümerik kütüphane ortamı kullanılmalıdır; farklı ortamlarda birebir aynı
kayan noktalı çıktılar garanti edilemez. Dolaylı bağımlılıklar da ortam
kaydından yeniden kurulmalıdır.

## Yöntem ve sızıntı kontrolü

Bağımsız 972 kayıtlı test dosyası adayları, yöntemleri, hiperparametreleri veya
eşikleri seçmek için kullanılmaz. 2.800 kayıtlı geliştirme kümesinde tabakalı,
karıştırılmış 5 katlı CV uygulanır. Her katmanda tamamen boş sütunlar yalnızca
eğitim verisine göre atılır; sayısal medyanlar, kategorik en sık değerler,
eksiklik göstergeleri, ölçekleme ve one-hot kodlama yalnızca gerçek eğitim
kayıtlarından öğrenilir. SMOTENC, karma sütunlar üzerinde atamadan sonra ve
one-hot/ölçeklemeden önce çalışır. ROS, SMOTENC ve CTGAN yalnız eğitim
kayıtlarını 1:1 oranına getirir. CTGAN eğitim kümesindeki hedefi kategorik
değişken olarak öğrenir; koşullu örnekleme sonrasında yalnız gerçek `y=1`
üretilmiş kayıtlar kabul edilir. Yeterli kayıt üretilemezse işlem hata verir.

Her model/yöntem için küçük ızgaradan ortalama katman PR-AUC'si en yüksek
hiperparametre seçilir; eşitliklerde varsayılan 0.5 eşiğindeki ortalama recall,
ardından F1 kullanılır. Seçilen adayın birleşik OOF tahminlerinde maksimum F1
eşiği belirlenir. Nihai model/yöntem seçimi birleşik OOF PR-AUC'ye; eşitlikte
OOF eşiğindeki recall, F1 ve daha az **yeni sentetik** kayıt sayısına dayanır.
ROS tekrarları yeni sentetik kayıt sayılmaz; toplam eklenen kayıt ayrıca
raporlanır. Testte kilitli eşik ve 0.5 eşiğindeki sonuçlar ayrı sütunlardadır.

Bu, iç içe CV değildir: aynı OOF tahminleri hiperparametre/eşik seçimi ve
geliştirme özeti için kullanılır. Dolayısıyla doğrulama skorları ve özellikle
eşikli ölçütler iyimser olabilir; bağımsız test genelleme değerlendirmesidir.
Şekillerdeki yöntem başına model ve genel model yalnızca geliştirme verisiyle
seçilir. Model/yöntemlerin tüm test sonuçlarını inceleyip sonradan en iyisini
seçmek testin kilidini bozar.

Güven aralıkları, seçilen modellerin **sabit tahminleri ve sabit eşikleri**
üzerinde sınıf tabakalı yüzdelik bootstrap aralıklarıdır; eğitim ve model seçimi
belirsizliğini içermez. Testteki eşleştirilmiş PR-AUC karşılaştırmalarında aynı
bootstrap indeksleri kullanılır. İki taraflı p-değeri, bootstrap farkının sıfırın
iki yanındaki oranlarından (+1 düzeltmesiyle) hesaplanır; altı yöntem çifti
için model başına Holm düzeltmesi de verilir. Bu keşifsel karşılaştırmalar tüm
modeller arasında ayrıca düzeltilmez. OOF grafik aralıkları da seçimin yapıldığı
aynı verinin betimsel aralıklarıdır.

## Sentetik veri ve sızıntı incelemeleri

SMOTENC ve CTGAN denetimleri her eğitim katmanı ve son tam eğitim için ayrı
yapılır. KS ve korelasyon karşılaştırmasında gerçek eğitim **azınlığı** referans,
DCR'de ise tüm gerçek eğitim kayıtları referanstır. KS p-değerleri çoklu test
düzeltmesi olmadan betimseldir; korelasyon farkı geçerli çiftler üzerinden
ortalama mutlak farktır. DCR, gerçek eğitim verisine fit edilen medyan atama,
standartlaştırma, one-hot ve tüm değişkenler için eksiklik göstergeleriyle
oluşturulan vektörlerin Öklid uzaklığının boyut kareköküne bölünmesidir. Tam
kopya eşiği `1e-12`, yakın kopya eşiği `0.05`'tir; bunlar özgün kayıt
ölçeğinde mesafe veya kanıtlanmış mahremiyet garantisi değildir.

Aralık taraması yaş için 0–120, TSH 0–100, T3 0–10, TT4 0–400, T4U 0–3 ve
FTI 0–400 sınırlarını kullanır; bunlar klinik tanı eşiği değil, birim ve
popülasyona bağlı kaba denetim eşikleridir. Ölçüm bayrağı `f` iken değerin
bulunması veya `t` iken bulunmaması tutarsızlık sayılır. İhlal oranlarının
paydası tüm sentetik kayıtlardır; gözlenen değer oranı ayrıca verilir.

`leakage_comparison.csv` yalnız geliştirme verisinden ayrılan bir kontrol kümesi
üzerinde eğitimden sonra ROS ile bölmeden önce ROS'u karşılaştırır; ortak kaynak
kayıt sayısını da bildirir. İkinci senaryoda doğrulama prevalansı da değişir,
bu nedenle fark yalnız kopya sızıntısına bağlanamaz. Eşik seçimi PR-AUC ve
ROC-AUC'yi değiştirmez; testten eşik seçmek eşikli ölçütleri şişirebilse de
alan ölçütlerine etkisi varmış gibi gösterilmez. Kontrol ayrıca
`python -m src.leakage_experiment` ile bağımsız çalıştırılabilir.

## Çıktılar

`results/tables/`: `dataset_summary.csv`, `hyperparameter_search.csv`,
`candidate_fold_metrics.csv`, `validation_metrics.csv`, `oof_predictions.csv`,
`model_selection.json`, `test_metrics.csv`, `test_predictions.csv`,
`paired_bootstrap_comparisons.csv`, `synthetic_ks.csv`,
`synthetic_audit_summary.csv`, `synthetic_dcr.csv`, `leakage_comparison.csv`.
`results/figures/`: `pr_auc_comparison.png`, `pr_and_calibration.png`,
`recall_precision_tradeoff.png`, `synthetic_dcr.png`. Grafikler 300 DPI'dır.
Çıktılar çalıştırıldıklarında üretilir; önceden hesaplanmış sonuç yoktur.
