# Veri dengeleme yöntemlerinin tiroid hastalığı sınıflandırmasına etkisi

**Araştırma sorusu:** Veri dengeleme yöntemleri doğrulama PR-AUC performansını
nasıl etkilemektedir?

**Rapor tarihi:** 12 Aralık 2026  
**İncelenen çalışma:** `results/` altındaki tam deney çıktıları

## Özet

Beş katlı çapraz doğrulamada, dengesiz verinin olduğu gibi kullanılması
Original, rastgele aşırı örnekleme (ROS), SMOTENC ve CTGAN yöntemleriyle dört
sınıflandırıcı üzerinde karşılaştırılmıştır. Birleşik katman dışı (OOF)
tahminlerde en yüksek ortalama kesinlik değeri XGBoost + ROS için 0,9889
bulunmuştur. Aynı modelin bağımsız testteki PR-AUC değeri 0,9946'dır
(%95 GA: 0,9819–1,0000).

ROS ve SMOTENC'in doğrulama üzerindeki etkisi modele bağlıdır: lojistik
regresyonda iyileşme, ağaç tabanlı modellerde küçük artış ve MLP'de küçük
azalma gözlenmiştir. CTGAN bütün modellerde Original koşulundan daha düşük
doğrulama PR-AUC'si üretmiştir. Testte Original, ROS ve SMOTENC arasındaki
hiçbir karşılaştırma, model içi Holm düzeltmesinden sonra %5 düzeyinde anlamlı
değildir. Bu nedenle bu veri ve deney düzeninde, basit veya sentetik dengelemenin
genel olarak üstün olduğu sonucuna varılamaz.

Çalışma, sızıntı kontrolü ve denetim bakımından güçlü bir çerçeve sunsa da,
özellikle iç içe olmayan model seçimi, tek veri bölümü, eğitim-test arasında
bulunan birebir aynı öznitelik vektörleri ve sentetik veri üretimindeki
sınırlamalar sonuçların yorumunu kısıtlamaktadır.

## 1. Veri ve deney tasarımı

Yerel UCI Thyroid Disease `allhypo` alt kümesinde 29 öznitelik kullanılmış;
negatif tanılar 0, üç hipotiroidi tanısı 1 olarak kodlanmıştır.

| Küme | Kayıt | Negatif | Pozitif | Pozitif oranı |
|---|---:|---:|---:|---:|
| Geliştirme | 2.800 | 2.580 | 220 | %7,86 |
| Bağımsız test | 972 | 901 | 71 | %7,30 |

Geliştirme kümesinde T3 değerlerinin %20,89'u, T4U'nun %10,61'i ve TSH'nin
%10,14'ü eksiktir. TBG her iki kümede de tamamen eksiktir. Eksiklikler yalnız
eğitim katmanından öğrenilen değerlerle giderilmiş ve o katmanda tümü boş olan
sütunlar çıkarılmıştır. Sayısal öznitelikler ölçeklenmiş, kategorik
öznitelikler one-hot kodlanmış ve eksiklik göstergeleri kullanılmıştır.

Geliştirme verisi üzerinde `random_state=42` ile karıştırılmış, tabakalı beş
katlı çapraz doğrulama uygulanmıştır. Original dışında, her eğitim katmanı
1:1 sınıf oranına getirilmiştir. SMOTENC, atama sonrasında ve one-hot
kodlamadan önce; CTGAN ise yalnız ilgili eğitim katmanındaki kayıtlardan
eğitilmiştir. Modeller L2 lojistik regresyon, Random Forest, XGBoost ve
MLP'dir. Küçük hiperparametre ızgaraları ortalama katman PR-AUC'sine göre
seçilmiştir.

Her model/yöntem çifti için eşik, seçilen adayın birleşik OOF tahminlerinde
F1'i en yüksek yapan nokta olarak belirlenmiştir. Nihai model/yöntem seçimi de
OOF PR-AUC üzerinden yapıldıktan sonra test verisi değerlendirilmiştir. Test
kümesine ait eşik sabit tutulmuş; ayrıca 0,5 eşiği de raporlanmıştır.

`results/environment_info.json` bu çalışmanın hızlı mod değil, **beş katman,
300 CTGAN epoch ve 1.000 bootstrap tekrarı** içeren tam çalışma olduğunu;
Python 3.10.11 ve 42 tohumunun kullanıldığını kaydetmektedir. Kaydedilen veri
dosyası SHA-256 değerleri mevcut yerel dosyalarla eşleşmektedir.

## 2. Doğrulama bulguları

Aşağıdaki değerler, her model/yöntem için seçilen hiperparametrelerle
oluşturulan birleşik OOF tahminlerinin PR-AUC'sidir. Bunlar hiperparametre
seçiminde kullanılan ortalama katman PR-AUC'siyle aynı hesap değildir.

| Model | Original | ROS | SMOTENC | CTGAN |
|---|---:|---:|---:|---:|
| Lojistik regresyon | 0,8731 | 0,8859 | 0,9007 | 0,5155 |
| Random Forest | 0,9825 | 0,9849 | 0,9883 | 0,8765 |
| XGBoost | 0,9807 | **0,9889** | 0,9845 | 0,9403 |
| MLP | 0,9396 | 0,9350 | 0,9373 | 0,7533 |

Original koşuluna göre ROS ve SMOTENC sırasıyla lojistik regresyonda 0,0129
ve 0,0276; Random Forest'ta 0,0025 ve 0,0059; XGBoost'ta 0,0083 ve 0,0038
puan artış sağlamıştır. MLP'de ise sırasıyla 0,0045 ve 0,0022 puan azalma
gözlenmiştir. CTGAN farkı modele göre −0,0404 ile −0,3575 puan arasındadır.
Bu farklar betimseldir; doğrulama seçiminde aynı verinin kullanılması nedeniyle
tek başlarına nedensel veya genellenebilir üstünlük kanıtı değildir.

## 3. Bağımsız test ve istatistiksel değerlendirme

Doğrulamada seçilen genel model **XGBoost + ROS**'tur (`learning_rate=0,05`,
`max_depth=5`). Kilitlenen eşik 0,50194'tür.

| Test ölçütü | Değer | %95 bootstrap GA |
|---|---:|---:|
| PR-AUC | 0,9946 | 0,9819–1,0000 |
| ROC-AUC | 0,9996 | 0,9988–1,0000 |
| Recall | 1,0000 | 1,0000–1,0000 |
| Precision | 0,9595 | 0,9103–1,0000 |
| F1 | 0,9793 | 0,9530–1,0000 |
| Brier skoru | 0,0028 | 0,0006–0,0058 |

Bu modelde hem kilitli eşikte hem de 0,5 eşiğinde testte 71 pozitifin tamamı
yakalanmış, 3 negatif pozitif olarak sınıflandırılmıştır. Recall için
bootstrap aralığının 1,0000–1,0000 olması, gözlenen 71 pozitifin tamamının
yakalanmasından kaynaklanır; gerçek yaşam duyarlılığının kesinlikle %100 olduğu
anlamına gelmez.

Testte aynı model içindeki yöntem çiftleri ortak indekslerle tabakalı
bootstrap kullanılarak karşılaştırılmıştır. XGBoost için ROS − Original
PR-AUC farkı 0,0006'dır (%95 GA: −0,0016–0,0041; model içi Holm düzeltilmiş
p=1,000). CTGAN, XGBoost'ta ROS'tan 0,0142 puan daha düşüktür
(ROS − CTGAN %95 GA: 0,0021–0,0325; düzeltilmiş p=0,024). XGBoost'ta
SMOTENC − CTGAN karşılaştırması düzeltmeden sonra %5 düzeyinde anlamlı
değildir (düzeltilmiş p=0,064). Diğer üç modelde CTGAN, her bir alternatiften
düzeltme sonrasında anlamlı derecede düşüktür. Original, ROS ve SMOTENC
arasındaki hiçbir test karşılaştırması model içi düzeltmeden sonra anlamlı
değildir.

Aralıklar sabit tahminler ve sabit eşikler için yüzdebirlik bootstrap
aralıklarıdır; eğitim verisinin yeniden örneklenmesi, model seçimi ve eşik
seçimi belirsizliğini kapsamaz. Holm düzeltmesi her model içindeki altı
karşılaştırmaya uygulanmıştır; dört modelin tamamı boyunca ek düzeltme
yapılmamıştır. Sonuçlar keşifsel olarak değerlendirilmelidir.

## 4. Sentetik veri kalitesi ve mahremiyet

Son tam geliştirme kümesindeki SMOTENC ve CTGAN üretimleri karşılaştırılmıştır.
İstatistiksel benzerlikte referans gerçek azınlık kayıtları, DCR hesabında tüm
gerçek eğitim kayıtlarıdır.

| Gösterge | SMOTENC | CTGAN |
|---|---:|---:|
| Ortalama mutlak korelasyon farkı | 0,0315 | 0,3569 |
| TSH için KS istatistiği | 0,0624 | 0,9363 |
| TSH > 100 veya < 0 oranı | %6,44 | %43,26 |
| Erkek ve gebe çelişkisi | %0,00 | %1,31 |
| T3 ölçüm bayrağı/değer tutarsızlığı | %0,00 | %8,77 |
| DCR medyanı | 0,0522 | 0,2163 |
| DCR ≤ 0,05 yakın kopya oranı | %47,12 | %1,19 |
| DCR ≤ 10⁻¹² tam kopya oranı | %0,00 | %0,00 |

CTGAN'ın özellikle TSH dağılımını ve değişkenler arası ilişkileri bu çalışmada
iyi koruyamadığı görülmektedir. Bunun CTGAN koşulundaki düşük performansla
ilişkili olması mümkündür; ancak burada nedensellik gösterilmemiştir.
TSH için üst sınır 100, tanısal değil kaba bir tarama sınırıdır: gerçek
geliştirme azınlığının da %7,27'sinde TSH 100'ün üzerindedir. Dolayısıyla
bu sınırın aşılması tek başına fizyolojik imkânsızlık anlamına gelmez.
KS sonuçları bağımlı sentetik örnekler ve çoklu karşılaştırmalar nedeniyle
yalnızca betimsel yorumlanmalıdır.

DCR, eğitim verisinde öğrenilen standartlaştırılmış ve kodlanmış gösterimde
Öklid uzaklığının boyut kareköküne bölünmesiyle hesaplanmıştır. 0,05 yakınlık
eşiği bu çalışmaya özgü bir tercihtir; tanımlanan gösterimde sıfır tam kopya
oranı veya yüksek mesafe mahremiyet garantisi sağlamaz. DCR, üyelik çıkarımı
gibi saldırı testlerinin yerini almaz.

**Denetim sınırlaması:** Sentetik kayıtlardaki eksiklik göstergesi 1 olduğunda
denetim, ilgili değeri tekrar eksik kabul eder. Buna karşılık sınıflandırıcıya
verilen sentetik girdide bu göstergeyle birlikte CTGAN'ın ürettiği sayısal
değer korunur; bu değer gerçek eksik kayıtların medyan atamasıyla aynı olmak
zorunda değildir. Bu nedenle denetlenen gösterimle modelin gördüğü gösterim
tam olarak aynı değildir; eksiklik/değer tutarlılığı ayrıca düzeltilip
incelenmelidir. SMOTENC de aynı gösterim dönüşümünü kullanır.

## 5. Veri sızıntısı kontrolü

Ayrı kontrol deneyinde yalnız geliştirme verisi kullanılmıştır. Eğitim
bölünmesinden sonra ROS yapılan durumda doğrulama PR-AUC'si 0,9142 ve ROC-AUC
0,9958 iken, bölmeden önce ROS yapılan durumda sırasıyla 0,9910 ve 0,9932
bulunmuştur. Farklar PR-AUC için **+0,0769**, ROC-AUC için **−0,0026**'dır.
Sızıntılı durumda 208 kaynak kayıt hem eğitimde hem doğrulamada yer almıştır.
Ancak doğrulama prevalansı ve örneklem büyüklüğü de değiştiğinden PR-AUC
artışı yalnız kayıt tekrarına atfedilemez; ROC-AUC bu örnekte artmamıştır.
Karar eşiğini testte seçmek eşikli ölçütleri etkiler, PR-AUC ve ROC-AUC gibi
eşikten bağımsız alanları değiştirmez.

Ana deneyde önişleme, yeniden örnekleme, hiperparametre ve eşik seçiminde test
kayıtları kullanılmamaktadır. Bununla birlikte ek incelemede, kimlikler arasında
ortaklık bulunmamasına rağmen geliştirme ve test kümesinde eksiklikler eşit
kabul edildiğinde **11 farklı öznitelik vektörünün** iki tarafta da bulunduğu
görülmüştür. Bunlar 20 geliştirme ve 13 test kaydına karşılık gelmektedir;
tamamı negatiftir. Aynı öznitelikler farklı hastalara da ait olabileceğinden bu
bulgu tek başına hasta tekrarı veya sızıntı kanıtı değildir; veri kökeni ve
olası tekrarlar araştırılmadan kümelerin kişi düzeyinde bağımsız olduğu
kesinleştirilmemelidir.

## 6. Proje kurgusunun değerlendirilmesi ve öneriler

**Güçlü yönler:** Yerel veri kullanımı, ayrı test bölümü, eğitim katmanına
özel önişleme ve dengeleme, OOF eşik seçimi, sabit tohum, ortam ve veri özeti
kaydı, sentetik veri denetimi ve eşleştirilmiş bootstrap birlikte ele
alınmıştır. Testte 0,5 eşiğinin ayrıca sunulması da eşik tercihini görünür
kılmaktadır.

**Temel sınırlamalar ve öncelikli geliştirmeler:**

1. Hiperparametre ve eşik seçimiyle doğrulama özeti aynı OOF tahminlerine
   dayanmaktadır. İç içe CV veya ayrı bir seçim kümesi kullanılarak seçim
   iyimserliği azaltılmalı; bağımsız test yalnız son doğrulama için
   kullanılmalıdır.
2. Sonuçlar tek bölme, tek tohum ve 71 pozitif test kaydına dayanmaktadır.
   Tekrarlı dış CV, farklı tohumlar ve mümkünse harici bir veri kümesiyle
   eğitim/örnekleme değişkenliği incelenmelidir. Mevcut test sonuçları
   görüldüğü için sonraki model geliştirmelerinde yeni bağımsız test gerekir.
3. SMOTENC komşulukları ölçekleme öncesi ham sayısal ölçekte belirlenmektedir;
   değişken ölçekleri komşuluk seçimini etkileyebilir. Yalnız eğitimden
   öğrenilen ölçeklemeyle komşuluk kuran alternatif kontrollü olarak
   karşılaştırılmalıdır.
4. CTGAN ve SMOTENC çıktılarında eksiklik göstergeleriyle atanan değerler
   tutarlı hale getirilmeli; denetlenen ve modelin gördüğü gösterimler
   eşleştirilmelidir. Klinik eşikler, birimler ve gerçek veri taban oranları
   alan uzmanıyla doğrulanmalıdır.
5. Test ve geliştirme bölümlerindeki aynı öznitelik vektörleri ve olası hasta
   tekrarları araştırılmalıdır. TSH gibi tanıyla yakından ilişkili öznitelikler
   ve veri toplama süreci gözden geçirilerek yüksek performansın klinik
   kullanılabilirliği ayrıca sorgulanmalıdır.
6. Tek bir bootstrap işaret-kuyruk p-değeri yaklaşımı ve model içi çoklu test
   düzeltmesi kullanılmıştır. Daha geniş karşılaştırma ailesi için düzeltme ve
   tekrarlı eğitim üzerinden belirsizlik analizi planlanmalıdır.

## Sonuç

Bu çalışmada dengelemenin etkisi sınıflandırıcıya bağlıdır. ROS ile XGBoost en
yüksek doğrulama PR-AUC'sini vermiş; ancak bağımsız testte Original, ROS ve
SMOTENC arasında istatistiksel olarak gösterilmiş bir üstünlük bulunmamıştır.
CTGAN'ın hem performansı hem de incelenen sentetik veri kalitesi daha zayıftır.
Dolayısıyla pratik başlangıç noktası, dengelenmemiş güçlü bir ağaç modeli ile
ROS ve SMOTENC'i karşılaştırmak; CTGAN'ı ise mevcut haliyle klinik kullanım
veya daha iyi performans için varsayılan çözüm olarak kabul etmemektir.

**Kaynak çıktılar:** `results/tables/validation_metrics.csv`,
`test_metrics.csv`, `paired_bootstrap_comparisons.csv`,
`synthetic_audit_summary.csv`, `synthetic_ks.csv`, `leakage_comparison.csv`,
`dataset_summary.csv`, `model_selection.json`; ortam bilgisi
`results/environment_info.json`. Grafikler `results/figures/` altındadır.
