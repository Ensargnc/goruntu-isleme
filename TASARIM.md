# Görüntü İşleme Laboratuvarı: Tasarım

Tarih: 2026-12-13

## Neden
Kullanıcı görüntü işlemeyi hiç bilmiyor ve en basitten başlamak istiyor.
Amaç, bir resmin sayılardan oluşan bir tablo olduğunu ve görüntü işlemenin
bu sayılarla yapılan hesap olduğunu, sonucu gözle görerek öğrenmek. Rakam
projesindeki gibi her işlem sıfırdan NumPy ile yazılır. Kütüphane sihirli
kutu olarak kullanılmaz.

## Hedefler
- Bir pencere: solda orijinal resim, sağda işlenmiş hali. İşlem seçilir,
  kaydırıcıyla ayarlanır, sonuç anında görülür.
- Kullanıcı kendi fotoğrafını açabilir. Hiç fotoğraf yoksa program kendi
  örnek resmini (renkli şekiller) üretir.
- Basitten zora dört basamak:
  1. Gri tonlama, parlaklık, kontrast
  2. Eşikleme (siyah-beyaz)
  3. Renk bulma: seçilen renkteki nesneyi bulup merkezini ve çerçevesini
     işaretlemek (robotların top takibinin temeli)
  4. Konvolüsyon: bulanıklaştırma ve kenar bulma (Sobel). Yapay zekâdaki
     CNN'lerin temeli.

## Hedef dışı (şimdilik)
- Web kamerası, OpenCV (sonraki adım olabilir).
- Yapay zekâ ile nesne tanıma.

## Olmaması gerekenler
- Hesabın kütüphaneye bırakılması. Pillow sadece resmi açmak, kaydetmek
  ve ekranda göstermek için kullanılır. Pillow'un filtreleri, SciPy ve
  OpenCV kullanılmaz.

## Yaklaşımlar
- **A) Sıfırdan NumPy laboratuvarı (SEÇİLDİ):** her işlemin içi görülür.
- **B) OpenCV + web kamerası:** hızlı ve etkileyici ama içi görünmez. A'dan sonra karşılaştırma için iyi bir devam.

## Kararlar (Claude'un önerisi, düzeltilebilir)
- **Konum:** `C:\Users\emrec\OneDrive\Desktop\codeproje\goruntu-isleme\`, git ile.
- **Kurulacak tek kütüphane:** Pillow (`pip install pillow`).
- **Resim gösterimi:** her resim, 0-1 arası değerlerden oluşan `(boy, en, 3)`
  boyutunda bir NumPy dizisidir. Gri resim `(boy, en)` boyutundadır.
  Büyük fotoğraflar açılırken uzun kenarı 600 piksel olacak şekilde
  küçültülür ki işlemler anında çalışsın.
- **Dosyalar:**
  - `islemler.py`: bütün hesaplar (pencereden bağımsız, testli):
    - `gri_ton`: 0.299 R + 0.587 G + 0.114 B. Ağırlıkların eşit olmamasının
      nedeni, gözün yeşile daha duyarlı olması.
    - `parlaklik`, `kontrast`, `esikle`
    - `rgb_den_hsv`: renk bulma için RGB'yi renk tonu, doygunluk ve
      parlaklığa (HSV) çevirir. Elle yazılır.
    - `renk_maskesi` ve `nesne_bul` (merkez, çerçeve, alan)
    - `konvolusyon`: çekirdeği resim üzerinde gezdirir. Döngü pikseller
      üzerinde değil, çekirdeğin hücreleri üzerinde kurulur; böylece hem
      hızlı hem okunur olur.
    - `bulaniklastir`, `kenar_bul` (Sobel)
  - `ornek.py`: örnek resim üretir (renkli daire, kare, üçgen, degrade arka plan).
  - `lab.py`: tkinter penceresi. Düğmeler: "Resim aç", "Örnek resim",
    "Sonucu kaydet". İşlem listesi ve işleme göre değişen kaydırıcılar var.
    Renk bulmada bulunan nesnenin çerçevesi ve merkezi resmin üzerine
    çizilir.
  - Her işlem için testler (`test_islemler.py`).
- **Sıra:** her basamak ayrı bir adım olur ve bittiğinde pencerede hemen
  denenebilir.

## Kurucuya kalanlar
- Kaydırıcı aralıkları, pencere yerleşimi, örnek resmin ayrıntıları.
