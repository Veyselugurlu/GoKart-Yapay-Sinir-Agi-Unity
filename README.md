# Yapay Sinir Ağıyla Go-Kart (Unity 6.3)

BLM5026 Bilgisayar Oyunlarında Yapay Zeka · Rapor 10 (Hafta 11) · Veysel Uğurlu
Bursa Teknik Üniversitesi, Bilgisayar Mühendisliği Yüksek Lisans · Doç. Dr. İzzet Fatih Şentürk

![Yapay sinir ağının sürdüğü go-kart](docs/week11/images/gokart_ann.gif)

Go-kart, beş ışınla ölçülen duvar yakınlığını (ön, sağ, sol, ön-sağ, ön-sol) giriş olarak alan 5-10-2 bir yapay sinir ağıyla sürülüyor. Ağ, bir sürücünün aynı durumlarda bastığı tuşları (gaz ve direksiyon) taklit etmeyi öğreniyor.

| Koşul (10 seed, her ağ 12 testte) | Normal başlangıç, 3 tur | Zor başlangıç, 3 tur |
|---|---|---|
| Temiz veri, 3 tur | %70 | %25 |
| Toparlanma örnekli veri, 3 tur | %100 | %100 |
| Temiz veri, 1 tur | %37.5 | %5 |
| Eski ağırlık güncellemesi (sigmoid türevi) | %57.5 | %15 |

Ayrıntılı açıklama, kod ve bütün deneyler: [docs/week11/README.md](docs/week11/README.md)

## Çalıştırma

1. Unity Hub → Add project from disk → bu klasör (Unity 6000.3.x).
2. Hazır modeli denemek için `docs/week11/data/example/` içindeki iki dosya proje klasöründeki `TrainingData/` klasörüne kopyalanır (`Assets` ile aynı seviyede).
3. `Assets/GoKart/Scenes/GoKartFinal.unity` açılır, ANNKart nesnesinde **Load From File** işaretlenir ve **Play**'e basılır.
4. Kendi verini toplamak için `CollectData.unity` açılır ve kart W/A/S/D veya ok tuşlarıyla sürülür; veri `TrainingData/trainingData_v2.csv` dosyasına eklenir. Eğitim için GoKartFinal'da Load From File kapalıyken Play'e basılır.
5. Ağın matematiği **Tools → Go-Kart → Run ANN self-check** ile sınanır.

## Proje yapısı

```
Assets/ANN/                 Neuron, Layer, ANN
Assets/GoKart/Scripts/      KartSensors, Drive, ANNDrive, TeacherDriver, TrackPath, GoKartExperiment
Assets/GoKart/Editor/       sahne kurucu, self-check, rapor görüntüleri (menü: Tools > Go-Kart)
Assets/GoKart/Scenes/       CollectData.unity, GoKartFinal.unity
Assets/Starter.unity        ders paketindeki başlangıç sahnesi (değiştirilmedi)
docs/week11/                rapor sayfası, grafikler, deney verisi, örnek model
tools/                      deney, grafik ve animasyon scriptleri (Python)
```

Her hafta ayrı bir `feature/...` dalında geliştirilir ve Pull Request ile `main` dalına birleştirilir.
