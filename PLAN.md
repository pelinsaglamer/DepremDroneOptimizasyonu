# Dönem Projesi: Ana Plan

> Bu dosya projenin tek referans noktasıdır. Kod, deneyler, makale ve grafiksel özet bu plana göre ilerler.
> İlerledikçe en alttaki **İlerleme Takibi** bölümündeki kutucukları işaretleyeceğiz.

---

## 0. Ödevin Gereksinimleri (Kontrol Listesi)

| # | Teslim / Beceri | Bu projede nerede karşılanıyor |
|---|---|---|
| 1 | IEEE formatında, en fazla 10 sayfalık makale | `paper/` (IEEEtran LaTeX, Overleaf uyumlu) |
| 2 | Makaledeki **her** sonucu üreten kod | `src/` + `experiments/run_all.py` (tek komutla tüm şekil ve tablolar) |
| 3 | Grafiksel özet | `graphical_abstract/` |
| 4 | **Modelleme**: problemi optimizasyon problemi olarak yazmak | Bölüm 3: MILP formülasyonu |
| 5 | **Uygun yöntem seçimi**: problemin yapısına uyan yöntem | Bölüm 4: MILP + LP gevşetmesi + yapıya özel sezgisel yöntemler |
| 6 | **Uygulama** | Python, HiGHS, OR-Tools |
| 7 | **Sonucu eleştirel değerlendirme** | Optimallik açığı, ölçeklenme, duyarlılık, arıza dayanıklılığı, kısıtlar |

Makalenin istenen yapısı: Abstract (150–250 kelime) + Index Terms, I. Introduction, II. Related Work, III. Problem Formulation, IV. Method, V. Experimental Setup, VI. Results and Discussion, VII. Conclusion and Limitations, References.

---

## 1. Konu: Neden "farklı" ve neden bu?

### Seçilen konu

**"Deprem Sonrası Acil Durum Haberleşmesi için Bağlantı Kısıtlı İHA (Drone) Baz İstasyonu Yerleşimi: 6 Şubat 2023 Antakya Vaka Çalışması"**

İngilizce başlık önerisi:
**"Connectivity-Constrained Placement of UAV Base Stations for Post-Earthquake Emergency Networks: A Mixed-Integer Optimization Case Study of Antakya"**

### Hikâye (Introduction'ın omurgası)

6 Şubat 2023 Kahramanmaraş depremlerinden sonra bölgedeki baz istasyonlarının önemli bir kısmı elektrik ve fiber bağlantısını kaybetti; enkaz altındakiler ve arama-kurtarma ekipleri iletişim kuramadı. Hızlı çözümlerden biri, havada asılı duran **drone'lara takılı mobil baz istasyonlarıdır**. Ancak:

1. Elimizde sınırlı sayıda drone vardır (**bütçe**),
2. Her drone yalnızca belirli bir yarıçaptaki kullanıcıyı kapsar (**kapsama**, kablosuz kanal fiziğinden gelir),
3. Her drone'un kullanıcı kapasitesi sınırlıdır (**kapasite**),
4. **En kritik nokta:** Drone'lar internete bağlı değilse işe yaramaz. Her drone, başka drone'lar üzerinden (çok sekmeli/multi-hop) sahadaki tek bir **ağ geçidine** (uydu terminalli mobil araç veya ayakta kalan bir baz istasyonu) bağlanmalıdır (**bağlantılılık**).

Soru: **K adet drone'u nereye koyalım ki internet erişimi olan kişi sayısı en büyük olsun?**

### Neden diğerlerinin aklına gelmez / neden güçlü

- Çoğu öğrenci TSP, sırt çantası, çizelgeleme, portföy veya basit regresyon seçer. Bu konu **gerçek bir Türk afet senaryosunu**, **kablosuz kanal fiziğini** (hava-yer yol kaybı modeli) ve **çizge bağlantılılığını** tek bir MILP modelinde birleştirir.
- Bilgisayar mühendisliğine doğrudan uyar: kablosuz ağlar, ağ tasarımı, çizge kuramı, algoritmalar.
- Klasik "Maximal Covering Location Problem" problemine **akış tabanlı bağlantılılık kısıtı** eklemek, problemi teorik olarak ilginç hale getirir (NP-zor, Steiner ağacı benzeri yapı). Bu, "yönteme yapıya göre karar verme" becerisini gösterir.
- **Eleştirel değerlendirme** için çok malzeme sunar: bağlantı kısıtını yok sayan "naif" çözümler kâğıt üzerinde daha fazla kişi kapsıyor gibi görünür ama gerçekte ağın büyük bir kısmı internetsiz kalır. Bu, makalenin en çarpıcı bulgusu olur.
- Grafiksel özet görsel olarak çok güçlü olur: Antakya haritası, nüfus ısı haritası, drone'lar, aralarındaki bağlantılar ve ağ geçidi.

### Yedek konular (ana konu bir sebeple olmazsa)

- **B) Sinir ağlarında katman bazında karışık hassasiyetli kuantizasyon:** Her katmana 2/4/8 bit atayarak bellek bütçesi altında doğruluk kaybını en aza indirmek. Çoktan seçmeli sırt çantası problemi (MCKP), ILP ile DP ve açgözlü yöntemin karşılaştırılması.
- **C) Karbon farkındalıklı ML eğitim işi çizelgeleme:** Türkiye elektrik şebekesinin saatlik karbon yoğunluğuna göre GPU işlerini zamanlamak. Zaman indeksli MILP.

---

## 2. Senaryo ve Veri

### 2.1 Çalışma alanı
- **Antakya (Hatay) merkezi**, yaklaşık 4 km × 4 km'lik bir sınır kutusu (koordinatlar kodda sabit tutulur).

### 2.2 Talep noktaları (kapsanacak kullanıcılar)
- **Birincil kaynak:** OpenStreetMap bina ayak izleri (`osmnx` veya Overpass API ile indirilir, `data/raw/` altına kaydedilir, böylece sonuçlar tekrar üretilebilir).
- Binalar ~100 m'lik hücrelerde kümelenir. Her hücrenin ağırlığı `w_i ≈ toplam bina taban alanı × kat sayısı × kişi/m²` formülüyle hesaplanır (kat sayısı yoksa varsayılan değer kullanılır).
- **İsteğe bağlı, çok özgün ek:** Copernicus EMS'nin 2023 Türkiye depremi için yayımladığı hasar sınıflandırma verisi (EMSR648) varsa, hasarlı binaların bulunduğu hücrelere daha yüksek öncelik ağırlığı verilir. Veri erişilemezse bu adım atlanır ve makalede "limitation" olarak belirtilir.
- **Yedek:** İnternet veya veri sorunu olursa, sentetik kümelenmiş (Gauss karışımı) nüfus dağılımı kullanılır. Sentetik örnekler ölçeklenme deneyleri için zaten gereklidir.

### 2.3 Aday drone konumları
- Alanı kaplayan düzenli bir ızgara (aralık 150–300 m). Bu aralık, örnek boyutunu |J| = 50 / 150 / 400 olacak şekilde ayarlamamızı sağlar.

### 2.4 Kanal modeli (Bilgisayar ve Haberleşme Mühendisliği dokunuşu)
- Hava-yer bağlantısı için **Al-Hourani vd. (2014)** modeli kullanılır: Görüş hattı (LoS) olasılığı `P_LoS(θ) = 1 / (1 + a·exp(-b(θ - a)))`. Ortalama yol kaybı LoS ve NLoS bileşenlerinin ağırlıklı toplamıdır.
- Kentsel ortam parametreleri (a, b, η_LoS, η_NLoS) makaleden alınır.
- İzin verilen en büyük yol kaybından (ör. 100–105 dB) ve sabit irtifadan (ör. 100 m) **kapsama yarıçapı r_c** hesaplanır. Böylece kapsama yarıçapı keyfi bir sayı değil, fizikten türetilmiş bir değer olur.
- Drone'lar arası (hava-hava) backhaul menzili `R_b` serbest uzay modelinden ya da sabit bir varsayımdan gelir. Duyarlılık analizinde bu değer değiştirilir.

### 2.5 Ağ geçidi
- Alanın kenarında, ayakta kalan bir noktaya yerleştirilmiş tek bir ağ geçidi `g` (uydu terminalli araç). Duyarlılık analizinde ağ geçidinin konumu değiştirilir (kenar ve merkez).

---

## 3. Matematiksel Formülasyon (Makale Bölüm III)

### Kümeler ve parametreler
| Sembol | Anlamı |
|---|---|
| I | Talep noktaları (nüfus hücreleri), ağırlık w_i |
| J | Aday drone konumları |
| g | Ağ geçidi düğümü |
| N(i) ⊆ J | i noktasını kapsayabilen adaylar, yani d(i,j) ≤ r_c olanlar |
| E | Backhaul kenarları: d(j,k) ≤ R_b olan (j,k) çiftleri ile g'ye R_b mesafesindeki adaylar (yönlü) |
| K | Mevcut drone sayısı |
| C | Drone başına kullanıcı kapasitesi |

### Karar değişkenleri
- `x_j ∈ {0,1}`: j konumuna drone konulur mu?
- `z_ij ∈ [0,1]`: i hücresindeki talebin j drone'u tarafından karşılanan oranı
- `f_jk ≥ 0`: Backhaul çizgesinde (j→k) kenarındaki sanal akış (bağlantılılığı modellemek için)

### Model (P)
```
max   Σ_i Σ_{j∈N(i)} w_i · z_ij                              (kapsanan nüfus)

s.t.  Σ_{j∈N(i)} z_ij ≤ 1                       ∀ i ∈ I         (talep en fazla bir kez sayılır)
      z_ij ≤ x_j                                ∀ i, j∈N(i)     (sadece kurulu drone hizmet verir)
      Σ_i w_i · z_ij ≤ C · x_j                  ∀ j ∈ J         (kapasite)
      Σ_j x_j ≤ K                                               (bütçe)

      -- Tek ürünlü akış ile bağlantılılık --
      Σ_{k:(g,k)∈E} f_gk = Σ_j x_j                              (g, kurulan her drone'a 1 birim gönderir)
      Σ_{(k,j)∈E} f_kj − Σ_{(j,k)∈E} f_jk = x_j  ∀ j ∈ J         (her kurulu drone 1 birim tüketir)
      f_jk ≤ K · x_j ,  f_jk ≤ K · x_k            ∀ (j,k) ∈ E    (akış sadece kurulu drone'lar arasında)
      x ∈ {0,1}^|J|,  z ≥ 0,  f ≥ 0
```

### Problem sınıfı
- **Karışık Tamsayılı Doğrusal Programlama (MILP)**: x ikili; z ve f sürekli.
- **NP-zor**: Kısıtlar kaldırıldığında Maximal Covering Location Problem (Church & ReVelle, 1974) elde edilir; bağlantı kısıtıyla birlikte Connected Facility Location / Steiner ağacı ailesine girer.
- Akış formülasyonu sayesinde model boyutu **polinomdur** (üstel sayıda kesit kısıtı gerekmez). Bu kararın gerekçesi makalede tartışılır.
- LP gevşetmesi zayıf olabilir (`f ≤ K·x` "big-M" tipindedir). Bu, Bölüm VI'da integrality gap olarak ölçülür ve tartışılır.

### Uzantılar (zaman kalırsa, öncelik sırasıyla)
1. **İki amaçlı analiz:** Drone sayısı ile kapsama arasındaki ödünleşim. K değeri taranarak ε-kısıt yöntemiyle **Pareto eğrisi** çıkarılır ("azalan getiri" noktası bulunur).
2. **Arıza dayanıklılığı:** Tek bir drone düştüğünde kapsamanın ne kadar azaldığı Monte Carlo ile ölçülür. Ayrıca her drone'un en az 2 komşusu olmasını şart koşan "dayanıklı" bir varyant (derece kısıtı) çözülür ve **sağlamlığın bedeli** (price of robustness) hesaplanır.
3. Ağ geçidi konumunun etkisi.

---

## 4. Yöntemler (Makale Bölüm IV)

| Kod adı | Yöntem | Neden uygun |
|---|---|---|
| **M0: Naif** | k-means merkezlerine veya en yoğun K hücreye drone koymak (bağlantıyı yok sayar) | Sahadaki ekibin sezgisel olarak yapacağı şey. Bağlantı kısıtının değerini gösterir. |
| **M1: MCLP (bağlantısız)** | Bağlantı kısıtları çıkarılmış MILP, sonra bağlantılılık kontrolü | "Fiziği bilmeyen optimizasyon" ne kaybettirir sorusunu yanıtlar |
| **M2: Tam MILP** | Model (P), **HiGHS** ile (branch-and-cut), zaman limiti 600 s | Küçük ve orta örneklerde kanıtlanmış optimal çözüm, büyüklerde MIP gap ile kalite garantisi |
| **M3: LP gevşetmesi** | x ∈ [0,1] | Üst sınır, integrality gap ölçümü |
| **M4: Bağlantılı açgözlü** | Ağ geçidinden başlayıp her adımda **mevcut ağa komşu** adaylardan marjinal kapsamayı en çok artıranı eklemek | Hızlı ve her zaman uygulanabilir (bağlı) çözüm. Kapsama fonksiyonu submodülerdir; bağlantı kısıtı bunu bozar, bu da tartışılır. |
| **M5: Benzetimli tavlama (SA)** | Komşuluk: bağlılığı koruyan ekle/çıkar/taşı hamleleri; M4'ten başlar | MILP'in zaman aşımına uğradığı büyük örneklerde iyi çözüm |
| (ops.) **M6: OR-Tools CP-SAT** | Aynı model, farklı çözücü | Çözücü karşılaştırması |

Ek doğrulama: Her yöntemin çıktısı `evaluate.py` içindeki bağımsız bir değerlendiriciyle kontrol edilir (bağlantılılık için BFS, kapasiteye göre atama ve kapsanan nüfus).

---

## 5. Deney Tasarımı (Makale Bölüm V–VI)

### 5.1 Örnekler
- **Gerçek:** Antakya, |J| ∈ {50, 150, 400} (ızgara aralığına göre), K ∈ {4, 6, …, 20}
- **Sentetik:** Ölçeklenme için |J| ∈ {50, 100, 200, 400, 800}, her boyut için 10 tohum (seed)

### 5.2 Ölçütler
- Kapsanan nüfus (%), kullanılan drone sayısı
- Çözüm süresi, MIP gap, LP gap
- Sezgisel yöntemlerin optimal çözüme göre açığı: `(OPT − H) / OPT`
- **Gerçekte bağlı kapsama:** Naif çözümlerde yalnızca ağ geçidine bağlı drone'ların kapsadığı nüfus sayılır
- Tek drone arızası sonrası beklenen kapsama

### 5.3 Deneyler → Şekil ve tablolar
| ID | Deney | Çıktı |
|---|---|---|
| E1 | Antakya, K=10: M0, M1, M2, M4 ve M5 çözümlerinin haritası | **Şekil 1** (ana görsel, grafiksel özetin temeli) |
| E2 | K taraması: kapsama–K eğrisi (Pareto) | **Şekil 2** |
| E3 | Yöntem karşılaştırma tablosu (kapsama, süre, gap) | **Tablo I** |
| E4 | Ölçeklenme: süre ve gap'in |J|'ye göre değişimi (log ölçek) | **Şekil 3** |
| E5 | Duyarlılık: R_b, C, irtifa (r_c) | **Şekil 4** (küçük çoklu grafikler) |
| E6 | Arıza dayanıklılığı ve sağlamlığın bedeli | **Tablo II** |
| E7 | Kanal modeli: irtifaya göre r_c eğrisi | **Şekil 5** (küçük, Bölüm III'te) |

### 5.4 Ortam
- MacBook (Apple Silicon), işlemci ve RAM makalede belirtilir. Python 3.12 (sanal ortamda), HiGHS (`highspy`), OR-Tools, NumPy, SciPy, NetworkX, scikit-learn, Matplotlib, osmnx/geopandas.
- Not: Sistemde Python 3.15 kurulu. Çözücü paketlerinin bu sürüm için hazır paketi olmayabileceğinden **Python 3.12 ile bir `venv`** kurulacak (`uv` veya Homebrew ile).
- Tüm rastgelelik sabit tohumlarla kontrol edilir. Sürümler `requirements.txt` dosyasında sabitlenir.

### 5.5 Baseline
- Ödevin istediği "baseline" M0 (naif yerleşim) ve M4 (açgözlü) olarak tanımlanır.

---

## 6. Depo Yapısı

```
OptimizationProject/
├── PLAN.md                     ← bu dosya
├── README.md                   ← kurulum ve "tüm sonuçları üret" komutu
├── requirements.txt
├── src/uavnet/
│   ├── data.py                 ← OSM indirme ve önbellek, hücreleme, sentetik üretici
│   ├── channel.py              ← Al-Hourani modeli, r_c hesabı
│   ├── instance.py             ← I, J, N(i), E kümelerini kurar
│   ├── milp.py                 ← M1, M2, M3 (HiGHS) ve ops. CP-SAT
│   ├── heuristics.py           ← M0, M4, M5
│   ├── evaluate.py             ← bağımsız doğrulayıcı ve arıza simülasyonu
│   └── plotting.py             ← tüm şekiller (tutarlı stil)
├── experiments/
│   ├── run_all.py              ← E1–E7'yi sırayla çalıştırır
│   └── configs/*.yaml
├── data/{raw,processed}/
├── results/{figures,tables,logs}/
├── tests/                      ← küçük örneklerde kaba kuvvet ile MILP karşılaştırması
├── paper/
│   ├── main.tex  (IEEEtran conference)
│   ├── refs.bib
│   └── figures/  (results/figures'tan kopyalanır)
└── graphical_abstract/
    └── graphical_abstract.png / .pdf
```

**Doğruluk testi:** |J| ≤ 15 olan küçük örneklerde tüm alt kümeleri deneyen kaba kuvvet çözümüyle MILP sonucunun aynı olduğu kontrol edilir. Bu, "uygulamanın doğru olduğunu" kanıtlamak için makalede bir cümleyle belirtilir.

---

## 7. Makale Planı (IEEE, ≤ 10 sayfa, iki sütun)

| Bölüm | İçerik | Hedef uzunluk |
|---|---|---|
| Abstract + Index Terms | Problem, model (MILP), yöntemler, ana bulgu (ör. "naif yerleşim nüfusun %X'ini internetsiz bırakıyor, MILP K=10 ile %Y kapsıyor ve 150 adayda N s içinde optimal") | 200 kelime |
| I. Introduction | 6 Şubat bağlamı, haberleşme kesintisi, drone baz istasyonları, katkılar (3 madde) | 0.75 s |
| II. Related Work | UAV-BS yerleşimi; MCLP / facility location; bağlantılı tesis yerleşimi; afet ağları | 0.75 s |
| III. Problem Formulation | Kanal modeli → r_c; model (P); problem sınıfı ve NP-zorluk | 1.5 s |
| IV. Method | Yöntem seçiminin gerekçesi, MILP, LP sınırı, açgözlü yöntem, SA (sözde kod) | 1.5 s |
| V. Experimental Setup | Veri, parametre tablosu, donanım ve yazılım, baseline | 1 s |
| VI. Results and Discussion | Şekil 1–4, Tablo I–II, eleştirel tartışma | 2.5–3 s |
| VII. Conclusion & Limitations | Statik model (zaman ve enerji yok), 2B ve sabit irtifa, nüfus tahmini belirsizliği, girişim (interference) modellenmedi, tek ağ geçidi | 0.5 s |
| References | 15–25 kaynak | 0.5–1 s |

### Başlangıç kaynakları (bibliyografik bilgiler yazım aşamasında doğrulanacak)
- A. Al-Hourani, S. Kandeepan, S. Lardner, "Optimal LAP Altitude for Maximum Coverage," *IEEE Wireless Commun. Lett.*, 2014.
- M. Mozaffari, W. Saad, M. Bennis, Y.-H. Nam, M. Debbah, "A Tutorial on UAVs for Wireless Networks," *IEEE Commun. Surveys & Tutorials*, 2019.
- R. Church, C. ReVelle, "The Maximal Covering Location Problem," *Papers of the Regional Science Association*, 1974.
- J. Lyu, Y. Zeng, R. Zhang, T. J. Lim, "Placement Optimization of UAV-Mounted Mobile Base Stations," *IEEE Commun. Lett.*, 2017.
- M. Alzenad, A. El-Keyi, F. Lagum, H. Yanikomeroglu, "3-D Placement of an UAV Base Station for Energy-Efficient Maximal Coverage," *IEEE Wireless Commun. Lett.*, 2017.
- Y. Zeng, R. Zhang, T. J. Lim, "Wireless Communications with Unmanned Aerial Vehicles: Opportunities and Challenges," *IEEE Commun. Mag.*, 2016.
- Connected facility location (ör. Eisenbrand vd., SODA 2008) ve tek ürünlü akış ile bağlantılılık formülasyonları.
- HiGHS çözücüsü (Huangfu & Hall, 2018) ve OR-Tools.
- 2023 Kahramanmaraş depremleri ve haberleşme altyapısına etkisi üzerine raporlar.

---

## 8. Grafiksel Özet

Tek bir yatay panel (ör. 1600×800 px), soldan sağa:
1. **Problem:** Antakya haritası, nüfus ısı haritası, ağ geçidi simgesi ve "K drone, nereye?" sorusu
2. **Model:** Küçük bir kutu içinde MILP özeti (kapsama + kapasite + akış ile bağlantılılık)
3. **Sonuç:** Optimal yerleşim haritası (drone'lar, kapsama daireleri ve backhaul bağlantıları), naif çözüm ile yan yana küçük karşılaştırma ve öne çıkan tek bir sayı ("+%X bağlı kapsama")

Matplotlib ile kodla üretilir (`plotting.py`), böylece grafiksel özet de tekrar üretilebilir olur.

---

## 9. Riskler ve Önlemler

| Risk | Önlem |
|---|---|
| OSM veya Copernicus verisine erişilemez | Sentetik yedek veri; indirilen veriler `data/raw` altında saklanır |
| Büyük örneklerde MILP çok yavaş | Zaman limiti ve MIP gap raporlama, SA, aday ızgarasını seyreltme. Bu durum "eleştirel değerlendirme" malzemesi olarak kullanılır. |
| Python 3.15 paket uyumsuzluğu | Python 3.12 ile venv |
| LP gevşetmesi zayıf | Daha sıkı formülasyon denemesi (ör. `f_jk ≤ (K−1)·x_j` ve geçerli eşitsizlikler); yapılamazsa tartışılır |
| Sayfa sınırı aşılır | Şekiller küçük çoklu grafik olarak verilir, ayrıntılar README'ye taşınır |

---

## 10. Zaman Çizelgesi (Teslim: 13 Aralık 2026 Pazar)

GitHub deposu: https://github.com/pelinsaglamer/DepremDroneOptimizasyonu

### Gün 1: 10 Aralık Perşembe (Kod + Deneyler + Makale I–V)
| İş | Kim | Durum |
|---|---|---|
| Ortam, kanal modeli, OSM verisi, örnek oluşturucu | Claude | ✅ |
| MILP (P), LP gevşetmesi, MCLP, derece-2 varyantı, komşu kesisi | Claude | ✅ |
| Açgözlü yöntem, SA, k-means, bağımsız değerlendirici | Claude | ✅ |
| Kaba kuvvet testleri (11/11) | Claude | ✅ |
| `run_all.py`, `make_figures.py`, grafiksel özet betiği | Claude | ✅ |
| Makale: Introduction, Related Work, Formulation, Method, Setup | Claude | ✅ |
| GitHub deposuna bağlanma ve ilk commit | Claude | ✅ |
| Tüm deneylerin çalıştırılması (E1–E7) | Bilgisayar | ✅ |
| (Gün 2'den öne çekildi) SA warm start ile MILP, E7 satır üretimi, Results + Conclusion + Abstract, tam taslak PDF (7 sayfa) | Claude | ✅ |

### Gün 2: 11 Aralık Cuma (Sonuçlar + Tam Taslak)
| İş | Kim |
|---|---|
| Deney çıktılarının incelenmesi; tuhaf sonuç varsa düzeltip yeniden çalıştırma | Claude |
| Şekillerin görsel kontrolü (etiket çakışması, okunabilirlik) | Claude |
| Sonuçların dondurulması: commit ve `v1-results` etiketi | Claude |
| VI. Results and Discussion (Tablo I–III, Şekil 2–5) | Claude |
| VII. Conclusion and Limitations + Abstract (150–250 kelime) | Claude |
| Tam taslak PDF'in derlenmesi ve GitHub'a push | Claude |
| **Taslağı okuyup anlamadığın yerleri ve itirazlarını not etmek** | Pelin |
| **`[Author Name]` alanını, bölüm ve üniversite bilgisini vermek** | Pelin |

### Gün 3: 12 Aralık Cumartesi (Revizyon + Kalite)
| İş | Kim |
|---|---|
| Pelin'in geri bildirimlerinin işlenmesi | Claude |
| Sayfa sınırı kontrolü (≤ 10 sayfa) ve gerekirse kısaltma | Claude |
| Sayı tutarlılığı: makaledeki her sayının JSON sonuçlarıyla eşleştiğinin kontrolü | Claude |
| Grafiksel özetin son hali | Claude |
| **Kaynakların doğrulanması (her kaynağın gerçekten var olduğu ve bilgilerinin doğru olduğu; Google Scholar ile)** | Pelin + Claude |
| **Projeyi anlatabilmek için Türkçe özet ve olası hoca soruları listesi** | Claude → Pelin |

### Gün 4: 13 Aralık Pazar (Son Kontrol + Teslim)
| İş | Kim |
|---|---|
| Temiz kurulum testi: GitHub'dan sıfırdan klonla → venv → `pytest` → `run_all.py --figures` | Claude |
| Son PDF ve son push | Claude |
| Teslim paketi: `main.pdf`, GitHub linki, `graphical_abstract.png` | Claude |
| **Son okuma ve teslim** | Pelin |
| Yedek zaman (beklenmeyen sorunlar için) | — |

---

## 11. İlerleme Takibi

Not: Deney kimlikleri kodda şöyle yeniden numaralandı: E1 ana örnek (harita + Tablo I), E2 K taraması, E3 ölçeklenme + kesi ablasyonu, E4 duyarlılık (R_b, C, h, gateway), E5 arıza dayanıklılığı (Tablo II), E6 kanal modeli.

Varsayılan parametreler (`experiments/config.py`): h=120 m, PL_max=105 dB, kentsel ortam → r_c=373 m; ızgara aralığı 300 m (|J|=221); R_b=800 m; K=10; C=20.000 kişi/İHA; gateway şehrin güneydoğusunda (4300, 300).

- [x] Konu onayı ve teslim tarihi (13 Aralık 2026)
- [x] Ortam: Python 3.12 venv (`.venv`)
- [x] `channel.py`: r_c hesabı ve kanal şekli
- [x] `data.py`: OSM indirme (16.132 bina, 1.332 hücre), sentetik üretici
- [x] `instance.py`
- [x] `milp.py`: M1, M2, M3, komşu kesisi ve derece-2 varyantı
- [x] `tests/`: kaba kuvvet doğrulaması (11/11 geçti)
- [x] `heuristics.py`: M0 (k-means), M4 (oran açgözlü), M5 (SA)
- [x] `evaluate.py`: BFS bağlılık kontrolü, kapasiteli atama LP'si, tek arıza analizi
- [x] `run_all.py` ve `make_figures.py`
- [x] Deneylerin tamamlanması ve sonuçların dondurulması (`v1-results`)
- [x] Makale tam taslağı (`paper/main.tex`, 7 sayfa)
- [x] Grafiksel özet (12 Ara: başlık hizası, etiket ve alt yazı çakışmaları düzeltildi)
- [x] README ve `requirements.txt` (12 Ara: eksik `highspy` eklendi, E7 ve yeni betikler README'ye yazıldı)
- [x] Sayı kontrolü: `experiments/check_numbers.py`, 77/77 iddia tutuyor. İki yuvarlama hatası düzeltildi: LP boşluğu %13–16 yerine %14–16, R_b=500 için %19,2 yerine %19,1.
- [x] Kaynak doğrulaması (12 Ara). TELKODER olarak geçen kaynak aslında SBB'nin "2023 Kahramanmaraş and Hatay Earthquakes Report" raporu (s. 86–89); künye ve giriş cümlesi düzeltildi. Doğrulanamayan ETC atfı ve hiç atıf almayan bertsimas2004 çıkarıldı. Kalan 21 kaynak klasik ve künyeleri kontrol edildi.
- [x] `SUNUM_VE_SORULAR.md`: Türkçe sunum akışı ve olası hoca soruları
- [ ] Yazar bilgisi (ad, bölüm, üniversite): kullanıcıdan bekleniyor
- [ ] 13 Ara: temiz klon ve kurulum testi, son PDF, teslim paketi
