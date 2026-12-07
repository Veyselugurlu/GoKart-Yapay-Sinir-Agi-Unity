# Hafta 11 · Rapor 10: Yapay Sinir Ağı Tabanlı Go-Kart

Bu sayfada go-kart projesinin Unity 6.3 sürümü, kodun nasıl çalıştığı ve yapılan deneyler anlatılmaktadır.

## 1. Kurulum

| Adım | Yapılan |
|---|---|
| Proje | Unity 6.3 LTS (6000.3.25f1), 3D, Built-in Render Pipeline |
| Giriş sistemi | Input System 1.20.0 kuruldu, Active Input Handling = Input System Package (New) |
| Ders paketi | ANNRacingStarter içe aktarıldı ve ayrı bir commit olarak değiştirilmeden kaydedildi |
| Sahneler | `Tools → Go-Kart → 1. Build CollectData and GoKartFinal scenes` menüsü Starter sahnesinden iki sahne üretir; Starter değiştirilmez |
| Zaman adımı | Fixed Timestep = 0.02 s; hareket ve kayıt FixedUpdate içinde yapılır |

- **CollectData:** Kart etkin, üzerinde `Drive` var; ANNKart kapalı.
- **GoKartFinal:** Kart kapalı, ANNKart etkin ve üzerinde `ANNDrive` var; kamera ANNKart'ı izler.

## 2. Kod

| Dosya | Görevi |
|---|---|
| `KartSensors.cs` | Ortak yardımcı sınıf. Beş ışını okur, kartı hareket ettirir, sayıları her dilde `.` ondalık işaretiyle yazar, dosya başlıklarını üretir. |
| `Drive.cs` | Klavyeyle sürüş; her adımda 5 sensör değeri ve basılan iki tuş `trainingData_v2.csv` dosyasına eklenir. |
| `ANNDrive.cs` | Veriyi okur ve denetler, ağı eğitir, `weights_v2.txt` dosyasını yazar; Load From File açıkken ağırlıkları yükleyip sürer. |
| `ANN.cs` | Ders paketindeki ağ; tanh türevi, iki geçişli güncelleme ve kayıpsız ağırlık yazma/okuma eklendi. |
| `TeacherDriver.cs` | Deneyler için klavyenin yerine geçen kural tabanlı sürücü. |
| `TrackPath.cs` | Parkurun orta çizgisi üzerinde ilerlemeyi ve yoldan çıkmayı ölçer; yalnızca ölçüm için kullanılır, kartlar görmez. |
| `GoKartExperiment.cs` | Build'i komut satırından çalıştırır: veri toplama, eğitim, test. |
| `AnnSelfCheck.cs` | `Tools → Go-Kart → Run ANN self-check`: 82 parametre, gradyan kontrolü, kaydet/yükle, bozuk dosya testi. |

### Sensörler

Karttan beş yöne 50 birim uzunluğunda ışın gönderilir: ön, sağ, sol, ön-sağ, ön-sol. Yalnızca parkurun `TerrainCollider` bileşeni sorgulanır, böylece diğer kart ve zemin düzlemi ölçümü bozmaz. Her ışın için yakınlık `1 - d/D` olarak hesaplanır (d: duvara uzaklık, D = 50). Işın duvara çarpmazsa değer 0 olur. Duvara yaklaştıkça değer 1'e yaklaşır.

```csharp
bool found = terrain.Raycast(new Ray(kart.position, direction), out RaycastHit hit, range);
inputs.Add(found ? 1.0 - Mathf.Clamp01(hit.distance / range) : 0.0);
```

### Veri dosyası

```
#GoKartANN v2;range=50;speed=25;rotationSpeed=100;fixedDeltaTime=0.02;columns=F,R,L,FR,FL,throttle,steer
0,0,0.619746,0.183854,0.418482,1,1
```

İlk satır ayarları taşır. Başka ayarlarla kaydedilmiş bir dosya eğitimde reddedilir. Yalnızca iki tuşun da bırakıldığı satırlar atlanır; ileri ve düz sürüş (`1,0`) geçerli bir örnektir.

### Eğitim

- Ağ: 5 giriş → 10 gizli nöron → 2 çıkış, iki katmanda da tanh. Ağırlık ve bias sayısı 10×(5+1) + 2×(10+1) = 82.
- Her epoch'ta örneklerin sırası sabit seed ile karıştırılır (Fisher-Yates), her örnekle bir kez `Train` çağrılır.
- Epoch sonunda ağırlıklar sabitken bütün örnekler yeniden tahmin edilir ve MSE hesaplanır: `MSE = toplam kare hata / (2 × örnek sayısı)`.
- Adaptive learning: MSE iyileşirse ağırlıklar saklanır ve öğrenme oranı %1 artırılır (en çok 0.2). İyileşmezse en iyi ağırlıklar geri yüklenir ve öğrenme oranı yarıya indirilir (en az 0.001).
- Eğitim sonunda en iyi ağırlıklar `weights_v2.txt` dosyasına yazılır: 1. satır ayarlar, 2. satır 82 sayı.

### ANN.cs'te yapılan düzeltmeler

| Önceki sürüm | Bu sürüm |
|---|---|
| Geri yayılımda sigmoid türevi `y(1-y)` | tanh türevi `1 - y²` |
| Çıkış ağırlıkları ham hatayla güncelleniyordu | Bütün katmanlar gradyanla güncelleniyor |
| Bir katmanın ağırlıkları, önceki katmanın gradyanı hesaplanmadan değişiyordu | Önce bütün gradyanlar, sonra bütün ağırlıklar |
| Ağırlıklar bilgisayarın dil ayarına göre yazılıyordu (`0,5` / `0.5`) | `InvariantCulture` ve `R` biçimi; sayı kaybı yok |
| Eksik veya bozuk ağırlık dosyası sessizce yükleniyordu | 82 sonlu sayı yoksa yükleme reddediliyor |

Self-check sonucu: 9/9 test geçti. Gradyan kontrolünde, analitik gradyan ile sayısal türev arasındaki en büyük göreli fark 1.1×10⁻⁷ çıktı.

## 3. Veri toplama

Deneylerin aynı koşullarla tekrar edilebilmesi için veri, klavye yerine `TeacherDriver` adlı kural tabanlı bir sürücüyle toplandı. Bu sürücü bir oyuncunun basabileceği tuşların aynısını üretir: gaz her zaman 1, direksiyon -1, 0 veya +1. Orta çizgide 14 birim ilerideki bir noktaya bakar ve o nokta 3 dereceden fazla yandaysa direksiyon kırar. Yolun sağı ile solu arasında yavaşça gezinir, böylece veri tek bir çizgiden oluşmaz. Ağ orta çizgiyi görmez; yalnızca beş sensör değerini ve basılan tuşları görür.

**Toparlanma örnekleri:** Bu seçenek açıkken sürücü yaklaşık 6 saniyede bir, 0,2 ile 0,5 saniye arasında rastgele bir yöne direksiyon kırar. Bu kısa sapma kaydedilmez, sapmadan sonra yola geri dönüş kaydedilir. Böylece veriye kötü bir konumdan düzelme örnekleri eklenir.

| Veri seti (10 seed) | Satır | Süre (s) | Sapma | Düz / sol / sağ (%) |
|---|---|---|---|---|
| Temiz, 3 tur | 8786 ± 60 | 175.7 | 0 | 84.3 / 4.8 / 10.9 |
| Toparlanma, 3 tur | 8457 ± 52 | 179.8 | 28.2 | 74.6 / 9.4 / 15.9 |
| Temiz, 1 tur | 2935 ± 43 | 58.7 | 0 | 84.2 / 5.0 / 10.8 |

Öğretmen sürücü 30 veri setinin hiçbirinde yoldan çıkmadı. Parkur çoğunlukla saat yönünde döndüğü için sağa dönüş örnekleri soldan fazladır.

![Veri dağılımı](images/data_distribution.png)

## 4. Deney düzeni

- Seed s hem veriyi toplayan sürücü hem ağın başlangıç ağırlıkları için kullanıldı; s = 1..10.
- Her ağ 500 epoch eğitildi, sonra **ayrı bir oturumda** ağırlıklar dosyadan yüklenerek test edildi.
- Her ağ 12 kez sürdü:
  - 4 normal başlangıç: turun 0, ¼, ½ ve ¾ noktasında, orta çizgide, yol yönünde.
  - 8 zor başlangıç: orta çizgiden 12 birim yana kaydırılmış ve aynı tarafa 30° çevrilmiş, yani duvara doğru bakıyor.
- Test şu durumlardan birinde biter: 3 tur tamamlanır, kart yoldan çıkar (merkezi duvarın üstüne çıkar), 10 saniye ilerleme olmaz ya da 600 saniye dolar.
- Her kare tam bir sabit adım (0.02 s) ilerletildi. Aynı komut aynı sonucu verir; bu, bir testin farklı bir build ile yeniden çalıştırılmasıyla doğrulandı.

| Koşul | Eğitim verisi | Fark |
|---|---|---|
| v2, temiz veri (3 tur) | temiz, 3 tur | bu sürümün kodu |
| v2, toparlanma verisi | toparlanma, 3 tur | veri |
| v2, temiz veri (1 tur) | temiz, 1 tur | veri miktarı |
| eski ağırlık güncellemesi | temiz, 3 tur | `ANN.legacyUpdate`: sigmoid türevi, ham hata |
| eski veri hazırlama | temiz, 3 tur | yuvarlama `Round(x)/2`, `&&` süzgeci, tekrarları silme, hedefleri [0,1]'e çevirme |
| kontrol: yarı gaz | temiz, 3 tur | v2 ağları, gaz 0.5 ile çarpılarak test edildi |
| kontrol: yalnızca dönüş satırları | temiz, 3 tur | direksiyonun 0 olduğu satırlar atıldı, başka değişiklik yok |

## 5. Sonuçlar

| Koşul | Eğitim satırı | En iyi MSE | Normal: 3 tur | Zor: 3 tur | Zor: ort. tur |
|---|---|---|---|---|---|
| v2, temiz veri (3 tur) | 8786 | 0.0575 ± 0.0009 | %70 | %25 | 0.81 |
| v2, toparlanma verisi (3 tur) | 8457 | 0.0791 ± 0.0035 | %100 | %100 | 3.00 |
| v2, temiz veri (1 tur) | 2935 | 0.0590 ± 0.0016 | %37.5 | %5 | 0.25 |
| eski ağırlık güncellemesi | 8786 | 0.0593 ± 0.0016 | %57.5 | %15 | 0.54 |
| eski veri hazırlama | 31 | 0.0189 ± 0.0023 * | %100 | %100 | 3.00 |
| kontrol: yarı gaz | 8786 | 0.0575 ± 0.0009 | %0 | %0 | 0.26 |
| kontrol: yalnızca dönüş satırları | 1375 | 0.0461 ± 0.0067 | %0 | %0 | 0.06 |

\* Hedefler [0, 1] aralığında olduğu için diğer MSE değerleriyle karşılaştırılamaz.

![Sürüş testi](images/success.png)

![Zor başlangıçlardan sürüş izleri](images/track_paths.png)

![Zor başlangıçta iki ağ](images/hard_start_compare.png)

![Eğitim hatası](images/mse_curves.png)

![Eğitim hatası ve sürüş](images/mse_vs_laps.png)

## 6. Gözlemler

1. **Toparlanma örnekleri en büyük farkı yarattı.** Temiz veriyle eğitilen ağlar zor başlangıçta testlerin yalnızca %25'inde 3 turu tamamladı. 58 yoldan çıkmanın 30'u ilk saniye içinde oldu (ortanca 0.69 s). Toparlanma örnekli veriyle eğitilen ağların 10'u da 120 testin hepsini tamamladı. Temiz veride kart hiç yolun kenarında, duvara dönük bir durumda bulunmadığı için ağ o durumda ne yapılacağını görmemiş olur.
2. **Düşük eğitim hatası iyi sürüş demek değildir.** En iyi süren koşulun (toparlanma verisi) MSE'si en yüksektir. MSE yalnızca ağın kayıtlı tuşlara ne kadar uyduğunu ölçer; kartın yolda kalıp kalmadığını ölçmez. Toparlanma verisinde direksiyon kırılan satırların payı daha yüksektir (%25.3 ve %15.7). "Yalnızca dönüş satırları" koşulu en düşük MSE'yi verdi ve hiçbir testi tamamlayamadı.
3. **Veri miktarı:** 1 turluk veriyle başarı normal başlangıçta %70'ten %37.5'e, zor başlangıçta %25'ten %5'e düştü.
4. **Eski ağırlık güncellemesi:** MSE neredeyse aynı (0.0593 ve 0.0575), ama sürüş daha kötü (%57.5 ve %70). Bu kuralda en iyi epoch ortalama 330'da kaldı, sonraki epoch'larda hata iyileşmedi ve adaptive learning ağırlıkları geri yükledi.
5. **Eski veri hazırlama beklenmedik biçimde başarılı oldu, ama kart yarı hızla gitti.** `Round(1) / 2 = 0.5` olduğu için gaz ve direksiyon komutları ±0.5'e iner. Ağ, eğitim verisinden geriye kalan 31 satırla eğitildi ve 3 turu ortalama 317 saniyede bitirdi; v2 ağları 175 saniyede bitiriyor. Bu başarının nedeni iki kontrol deneyiyle arandı:
   - v2 ağlarının gazı yarıya indirildiğinde hiçbir test tamamlanmadı; 120 testin hepsi yoldan çıkmayla bitti. Hız yarıya inip dönüş hızı aynı kalınca kartın aynı direksiyon komutuyla çizdiği eğri iki kat keskinleşir.
   - v2 verisinden yalnızca düz satırlar atıldığında da hiçbir test tamamlanmadı.

   Yani başarı bu iki değişikliğin hiçbirinden tek başına gelmiyor. Gerçek nedeni bu deneylerle ayrıştırılamadı. Olası bir açıklama şu: eski yolda gaz ve direksiyon birlikte yarıya indiği için virajların eğriliği aynı kalıyor, kart ise aynı yolu iki kat daha fazla adımda ve daha sık düzeltme yaparak gidiyor.

## 7. Sınırlamalar

- Veri, bir insan yerine kural tabanlı bir sürücüyle toplandı. Bir oyuncunun verisi daha gürültülü ve daha az düzenli olur.
- Kart transform ile hareket ettiği için duvarın içinden geçebilir. "Yoldan çıkma", kartın merkezinin duvarın üstüne çıkması olarak ölçüldü.
- Sonuçlar tek bir parkura, 25 birim/s hıza ve 5 ışınlı bu sensör düzenine aittir.

## 8. Yeniden üretme

```bash
# Unity: Tools > Go-Kart > 1. Build scenes, 2. Windows build, Export terrain heights
python tools/make_centerline.py TrainingData/terrain_heights.csv   # Resources/centerline.csv
python tools/run_experiments.py --seeds 10 --workers 4             # yaklaşık 40 dakika
python tools/plot_experiments.py                                   # grafikler ve summary.json
```

Tablolar: [collect.csv](data/collect.csv), [train.csv](data/train.csv), [tests.csv](data/tests.csv), [epochs.csv](data/epochs.csv), [summary.json](data/summary.json). Ham kayıtlar (veri setleri, ağırlıklar, sürüş izleri) boyutları nedeniyle depoya konmadı; örnek bir veri seti ve model [data/example](data/example) klasöründedir.

## Unity Editor görüntüleri

| | |
|---|---|
| ![](images/editor/02_collect_kart_drive.png) CollectData, Drive | ![](images/editor/03_play_collect_rays.png) Veri toplama, Scene görünümünde ışınlar |
| ![](images/editor/04_final_anndrive.png) GoKartFinal, ANNDrive | ![](images/editor/05_play_training.png) Eğitim: MSE, alpha, ilerleme |
| ![](images/editor/06_play_inference.png) Ağırlıklar yüklendi, ağ sürüyor | ![](images/editor/07_selfcheck_console.png) ANN self-check 9/9 |
