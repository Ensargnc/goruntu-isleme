"""Resim dosyalarını açma, kaydetme ve ekranda gösterilecek hale getirme.

Pillow kütüphanesini SADECE bunun için kullanıyoruz. Bütün hesaplar
islemler.py'de, kendi NumPy kodumuzda.
"""
import numpy as np
from PIL import Image, ImageOps


def yukle(yol, en_buyuk=600):
    """Resmi açar ve (boy, en, 3) boyutunda, değerleri 0-1 olan bir diziye çevirir.

    - Telefon fotoğrafları çoğu zaman yan yatık kaydedilir ve dosyaya
      "döndür" etiketi (EXIF) konur. exif_transpose bu dönüşü uygular.
    - Gri ya da saydam (RGBA) resimler de 3 kanallı RGB'ye çevrilir. Böylece
      her işlem aynı biçimle çalışır.
    - Büyük fotoğraflar, uzun kenarı `en_buyuk` piksel olacak şekilde
      küçültülür. 12 megapiksellik bir fotoğrafta her kaydırıcı hareketi
      saniyeler sürerdi.
    """
    with Image.open(yol) as resim:
        resim = ImageOps.exif_transpose(resim).convert("RGB")
        resim.thumbnail((en_buyuk, en_buyuk), Image.Resampling.LANCZOS)
        return np.asarray(resim, dtype=np.float64) / 255.0


def diziden_resme(dizi):
    """0-1 değerli NumPy dizisini Pillow resmine çevirir (2 boyutlu dizi gri, 3 boyutlu dizi renkli olur)."""
    baytlar = np.round(np.clip(dizi, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(baytlar)


def kaydet(dizi, yol):
    diziden_resme(dizi).save(yol)
