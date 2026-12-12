# Görüntü İşleme Laboratuvarı: Uygulama Planı

> **Ajanlar için:** GEREKLİ BECERİ: superpowers:executing-plans ya da superpowers:subagent-driven-development. Adımlar `- [ ]` biçiminde.

**Amaç:** Görüntü işlemenin temellerini sıfırdan NumPy ile yazılmış işlemlerle, solda orijinal ve sağda sonuç gösteren bir tkinter penceresinde öğretmek.

**Mimari:** `islemler.py` saf NumPy hesaplarını içerir ve testlidir. `resim_io.py` Pillow ile açma, kaydetme ve gösterime çevirme işlerini yapar. `ornek.py` örnek resim üretir. `lab.py`'deki `ISLEMLER` tablosu her işlemin fonksiyonunu ve kaydırıcılarını tanımlar. `uygula(ad, resim, ayarlar)` testlidir, pencere bu tabloyu okuyarak kendini kurar.

**Teknoloji:** Python 3.14, NumPy, Pillow 13 (sadece aç, kaydet, göster), tkinter, unittest.

**Tasarım belgesi:** `TASARIM.md`

## Genel Kurallar
- Klasör `C:\Users\emrec\OneDrive\Desktop\codeproje\goruntu-isleme\`. Git kullanılır, kimlik önceki projelerdeki gibidir.
- Resim, değerleri 0-1 arası olan float64 `(boy, en, 3)` dizisidir. Gri resim `(boy, en)` boyutundadır. Her işlem girdisini değiştirmez, yeni bir dizi döner.
- Pillow'un filtreleri, SciPy ve OpenCV kullanılmaz.
- Türkçe adlar ve öğretici yorumlar kullanılır. Dosyalar yazıldıkça `code -r` ile açılır.

## Gözden Geçirme Odağı
1. **Fotoğraf türleri:** Gri tonlu, saydamlığı (alfa kanalı) olan PNG ve yan yatmış (EXIF yönü) telefon fotoğrafı açılabilmeli. Testi Görev 1'de.
2. **Değer aralığı:** Hiçbir işlem 0-1 dışına taşan değer üretmemeli (parlaklık, kontrast, kenar). Testi Görev 1 ve 3'te.
3. **Renk tonunun döngüsel olması:** Kırmızı 0° ile 360° arasında ikiye bölünür. 350°'yi arayınca 5° de bulunmalı. Testi Görev 2'de.
4. **Resimde aranan renk yoksa** hata çıkmamalı, "bulunamadı" denmeli. Testi Görev 2'de.
5. **Kenar pikselleri:** Konvolüsyonda çıktı girdiyle aynı boyutta olmalı ve kenarlarda yapay bir çizgi oluşmamalı. Düz renkli bir resimde kenar sonucu sıfır olmalı. Testi Görev 3'te.

---

### Task 1: Temel: açma, örnek resim, gri ton, parlaklık, kontrast, eşik ve pencere

**Dosyalar:** `.gitignore`, `resim_io.py`, `ornek.py`, `islemler.py`, `lab.py` ve testleri (`test_islemler.py`, `test_resim_io.py`, `test_lab.py`).

**Arayüz (üretir):**
- `resim_io.yukle(yol, en_buyuk=600) -> ndarray (boy, en, 3)`: EXIF yönü düzeltilir, RGB'ye çevrilir, uzun kenar `en_buyuk` değerini aşmayacak şekilde küçültülür.
- `resim_io.diziden_resme(dizi) -> PIL.Image`: 2 boyutlu dizi gri, 3 boyutlu dizi RGB olur. Değerler kırpılır ve uint8'e çevrilir.
- `resim_io.kaydet(dizi, yol) -> None`
- `ornek.ornek_resim(boy=400, en=600) -> ndarray`: degrade arka plan üzerinde kırmızı daire, yeşil kare ve mavi üçgen.
- `islemler.gri_ton(r) -> (boy, en)`: `0.299 R + 0.587 G + 0.114 B`
- `islemler.parlaklik(r, miktar)`: miktar [-1, 1], sonuç kırpılır.
- `islemler.kontrast(r, kat)`: kat [0, 3], `(r - 0.5) * kat + 0.5`, sonuç kırpılır.
- `islemler.esikle(gri, esik) -> 0/1 float`
- `lab.ISLEMLER`: `{ad: (fonksiyon, [(ayar_adi, etiket, en_az, en_cok, adim, varsayilan), ...])}`
- `lab.uygula(ad, resim, ayarlar: dict) -> ndarray`
- `lab.LabPenceresi(kok)` ve `lab.main()`

- [ ] **RED:**
  - `test_gri_ton_agirliklar`: saf kırmızı → 0.299, saf yeşil → 0.587, beyaz → 1
  - `test_parlaklik_kirpar`: 0.9 + 0.3 → 1.0, 0.1 - 0.3 → 0.0
  - `test_kontrast_orta_gri_sabit`: 0.5 her `kat` için 0.5 kalır. kat=0 her şeyi 0.5 yapar. kat=2 iken 0.75 → 1.0
  - `test_esikle`: [0.2, 0.6] eşik 0.5 → [0, 1]
  - `test_girdi_degismez`: işlemlerden sonra girdi dizisi aynı kalır
  - `test_yukle_gri_alfa_ve_buyuk`: geçici klasörde L modlu, RGBA ve 2000×1000 PNG'ler. Hepsi `(boy, en, 3)` ve 0-1 arası. Büyük olan `(300, 600, 3)` olur
  - `test_yukle_exif_yonu`: EXIF Orientation=6 olan 40×20 JPEG `(40, 20, 3)` olarak döner
  - `test_kaydet_ve_geri_oku`: kaydet → yükle, 1/255 hassasiyetle aynı
  - `test_ornek_resim`: şekil `(400, 600, 3)`, dairenin merkezinde R > 0.8, G < 0.3
  - `test_uygula_her_islem`: `ISLEMLER` içindeki her ad varsayılan ayarlarla çalışır, 2 ya da 3 boyutlu ve 0-1 arası bir sonuç döner
- [ ] **GREEN:** Dosyalar yazılır. `lab.py`'deki pencere düzeni: solda ve sağda en fazla 420×420 iki resim, sağda işlem için radyo düğmeleri, seçilen işleme göre kurulan kaydırıcılar, altta "Resim aç", "Örnek resim" ve "Sonucu kaydet" düğmeleri. Kaydırıcı her değiştiğinde sonuç güncellenir.
- [ ] **Doğrula:** `python -m unittest` OK. Duman testi: pencere açılır, her işlem seçilip kaydırıcılar oynatılır ve pencere kapatılır.
- [ ] **Commit:** "Laboratuvar: temel işlemler ve pencere"

### Task 2: Renk bulma

**Arayüz:**
- `rgb_den_hsv(r) -> (boy, en, 3)`: ton (h) 0-360 derece, doygunluk (s) ve parlaklık (v) 0-1 arası.
- `renk_maskesi(r, ton, tolerans=20, en_az_doygunluk=0.4, en_az_parlaklik=0.2) -> bool (boy, en)`: döngüsel ton farkı ≤ tolerans.
- `nesne_bul(maske, en_az_alan=30) -> dict | None`: `{"merkez": (satır, sütun), "kutu": (üst, sol, alt, sağ), "alan": n}`. Maskedeki bütün piksellerin ortak merkezi ve çerçevesi hesaplanır (bağlı bileşen ayrımı yok, bu kural yorumda yazılı).
- `cerceve_ciz(r, kutu, merkez, renk=(1, 1, 0)) -> ndarray`: 2 piksel kalınlığında çerçeve ve merkezde artı işareti çizer.
- `lab.ISLEMLER["Renk bul"]`: ton ve tolerans kaydırıcıları. Sonuç olarak bulunmayan pikseller soluklaştırılır ve çerçeve çizilir. Pencerede "Merkez: (x, y), alan: N piksel" ya da "Bu renk bulunamadı" yazar.

- [ ] **RED:** saf renklerin tonları (kırmızı 0, yeşil 120, mavi 240, sarı 60), gri pikselin doygunluğu 0, 350° araması 5°'yi bulur (döngüsellik), örnek resimde kırmızı arayınca merkez dairenin merkezine 3 pikselden yakın, mor arayınca `None` döner, çerçeve doğru piksellere çizilir ve girdi değişmez.
- [ ] **GREEN**, `python -m unittest` OK, duman testinde örnek resimde kırmızı, yeşil ve mavi bulunur.
- [ ] **Commit:** "Renk bulma"

### Task 3: Konvolüsyon, bulanıklaştırma, kenar bulma

**Arayüz:**
- `konvolusyon(gri, cekirdek) -> aynı boyut`: kenarlar `np.pad(mode="edge")` ile doldurulur. Çekirdek ters çevrilir (gerçek konvolüsyon). Döngü çekirdeğin hücreleri üzerinde kurulur.
- `bulaniklastir(r, boyut)`: boyut tek sayı, kutu çekirdeği `1/boyut²` kullanılır. 3 kanallı resimde her kanala ayrı uygulanır.
- `kenar_bul(r) -> gri (boy, en)`: Sobel gx ve gy hesaplanır, `hypot(gx, gy) / 4` alınır ve 0-1 aralığına kırpılır.
- `lab.ISLEMLER`: "Bulanıklaştır" (boyut 1-21, tek sayılar) ve "Kenar bul" (ön bulanıklık boyutu ayarıyla).

- [ ] **RED:** birim çekirdek resmi değiştirmez, kaydırma çekirdeği resmi bir piksel kaydırır (ters çevirmeyi doğrular), düz resim bulanıklaşınca aynı kalır, düz resimde kenar sonucu her yerde 0 olur, dikey bir sınırda kenar sadece sınır sütunlarında > 0.5 olur, ortalama korunur ve çıktı boyutu aynı kalır.
- [ ] **GREEN**, `python -m unittest` OK, duman testi yapılır.
- [ ] **Commit:** "Konvolüsyon, bulanıklaştırma, kenar bulma"
