"""Görüntü işleme işlemleri, sıfırdan NumPy ile.

TEMEL FİKİR: bir resim, sayılardan oluşan bir tablodur.
  Renkli resim: (boy, en, 3) boyutunda bir dizi. Her pikselin 3 sayısı var:
                kırmızı (R), yeşil (G), mavi (B). Hepsi 0 ile 1 arasında.
                (0, 0, 0) siyah, (1, 1, 1) beyaz, (1, 0, 0) saf kırmızı.
  Gri resim:    (boy, en) boyutunda. Her pikselin tek bir parlaklık değeri var.
Görüntü işleme, bu sayılarla hesap yapmaktır. Buradaki her işlem girdisini
değiştirmez, yeni bir dizi döner.
"""
import numpy as np


def gri_ton(r):
    """Renkli resmi griye çevirir: her pikselin R, G, B değerlerinin ağırlıklı ortalaması.

    Neden eşit ağırlık değil? İnsan gözü yeşile çok, maviye az duyarlıdır.
    Aynı parlaklıktaki yeşil bize kırmızıdan, kırmızı da maviden daha parlak
    görünür. Bu ağırlıklar (televizyon standardından gelir) bunu taklit eder.
    """
    return 0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]


def parlaklik(r, miktar):
    """Her sayıya aynı miktarı ekler: pozitifse resim aydınlanır, negatifse kararır.

    0-1 dışına taşan değerler kırpılır. Bu yüzden çok aydınlatınca açık
    renkler bembeyaz olur ve oradaki ayrıntı kaybolur (fotoğrafta "patlama").
    """
    return np.clip(r + miktar, 0.0, 1.0)


def kontrast(r, kat):
    """Değerleri orta griden (0.5) uzaklaştırır (kat > 1) ya da yaklaştırır (kat < 1).

    0.5'ten büyük değerler daha da büyür, küçükler daha da küçülür. Böylece
    açık ile koyu arasındaki fark artar. kat = 0 ise her şey düz gri olur.
    """
    return np.clip((r - 0.5) * kat + 0.5, 0.0, 1.0)


def esikle(gri, esik):
    """Eşikten parlak pikseller beyaz (1), diğerleri siyah (0) olur.

    Robotlarda çok kullanılır: örneğin çizgi izleyen robotun sensörü de
    aslında "çizgi mi, zemin mi?" diye bir eşikle karar verir.
    """
    return (gri > esik).astype(np.float64)
