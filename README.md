# Görüntü İşleme Laboratuvarı

Bir resme uygulanan işlemin sonucunu yan yana gösteren küçük bir laboratuvar. Bütün hesaplar NumPy ile sıfırdan yazıldı, OpenCV kullanılmadı. Pillow yalnızca resmi açıp göstermek için var.

![İşlemler sırayla deneniyor](gorsel/lab.gif)

![Renk bulma](gorsel/renk-bulma.png)

*Renk bulma: kırmızı nesne bulunur, çerçevesi ve merkezi çizilir. Robotların renkli topu takip etmesi de bu mantıkla çalışır.*

![Kenar bulma](gorsel/kenar-bulma.png)

*Kenar bulma: Sobel çekirdekleri komşu pikseller arasındaki farkı ölçer.*

## İşlemler

| İşlem | Ne yapıyor? |
|---|---|
| Gri ton, parlaklık, kontrast | Piksel değerlerini değiştirir |
| Eşikleme | Resmi siyah beyaza ayırır |
| Renk bulma | HSV renk uzayında seçilen rengi arar, merkezini ve alanını verir |
| Bulanıklaştırma | Komşu piksellerin ortalamasını alır |
| Kenar bulma | Sobel ile kenarları çıkarır |

## Çalıştırma

```
pip install numpy pillow
python lab.py
```

Kendi resmini açabilir ya da hazır örnek resmi kullanabilirsin. Testler: `python -m unittest`

## Dosyalar

| Dosya | İşi |
|---|---|
| `islemler.py` | Bütün hesaplar |
| `lab.py` | Pencere |
| `ornek.py` | Örnek resim |
| `resim_io.py` | Resim açma ve kaydetme |

## Sınırı

Kamerayla canlı çalışmaz, tek resim işler. Renk bulma ışıktan etkilenir ve aynı renkteki iki nesneyi ayıramaz.

Kod, yapay zekâ desteğiyle geliştirildi.
