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


# ---------------------------------------------------------------------------
# RENK BULMA
# RGB'de "kırmızı"yı tarif etmek zordur: koyu kırmızı (0.5, 0, 0) ile açık
# kırmızı (1, 0.6, 0.6) sayıca çok farklıdır. Bu yüzden rengi üç başka sayıyla
# anlatırız (HSV):
#   H (ton):         rengin kendisi, bir çember üzerinde derece:
#                    0° kırmızı, 60° sarı, 120° yeşil, 180° camgöbeği,
#                    240° mavi, 300° mor, 360° yine kırmızı.
#   S (doygunluk):   ne kadar "renkli"? 0 = gri, 1 = saf renk
#   V (parlaklık):   ne kadar aydınlık? 0 = siyah
# Böylece "kırmızı" = "tonu 0° civarında, yeterince doygun ve parlak" olur.
# Gölgede kalan bir top bile aynı tonda görünür, sadece V'si düşer.
# ---------------------------------------------------------------------------

def rgb_den_hsv(r):
    """(boy, en, 3) RGB resmi HSV'ye çevirir: H derece (0-360), S ve V 0-1 arası."""
    R, G, B = r[..., 0], r[..., 1], r[..., 2]
    en_buyuk = r.max(axis=-1)
    en_kucuk = r.min(axis=-1)
    fark = en_buyuk - en_kucuk  # renklilik: gri pikselde 0

    V = en_buyuk
    # Siyahta (V = 0) sıfıra bölmemek için önce 1'e bölüyoruz, sonra 0 yapıyoruz
    S = np.where(en_buyuk > 0, fark / np.where(en_buyuk > 0, en_buyuk, 1), 0.0)

    # Ton: hangi kanal en büyükse çemberin o bölgesindeyiz (R: 0°, G: 120°, B: 240°),
    # diğer iki kanalın farkı da o bölgede ne kadar ileri/geri olduğumuzu söyler.
    guvenli_fark = np.where(fark > 0, fark, 1)
    H = np.zeros_like(V)
    kirmizi_en_buyuk = (en_buyuk == R) & (fark > 0)
    yesil_en_buyuk = (en_buyuk == G) & (fark > 0) & ~kirmizi_en_buyuk
    mavi_en_buyuk = (fark > 0) & ~kirmizi_en_buyuk & ~yesil_en_buyuk
    H = np.where(kirmizi_en_buyuk, 60 * ((G - B) / guvenli_fark), H)
    H = np.where(yesil_en_buyuk, 60 * ((B - R) / guvenli_fark) + 120, H)
    H = np.where(mavi_en_buyuk, 60 * ((R - G) / guvenli_fark) + 240, H)
    H = H % 360  # negatif açıları çemberde doğru yere taşı (-5° = 355°)

    return np.stack([H, S, V], axis=-1)


def renk_maskesi(r, ton, tolerans=20, en_az_doygunluk=0.4, en_az_parlaklik=0.2):
    """Tonu `ton` dereceye `tolerans` kadar yakın olan pikseller için True dönen bir maske.

    Grimsi (doygunluğu düşük) ve çok karanlık pikseller elenir: onların tonu
    anlamsızdır, çünkü griye ya da siyaha yakın bir pikselin "rengi" yoktur.
    """
    hsv = rgb_den_hsv(r)
    # Çember üzerinde uzaklık: 350° ile 5° arası 345° değil 15° uzaktır
    ton_farki = np.abs(hsv[..., 0] - ton) % 360
    ton_farki = np.minimum(ton_farki, 360 - ton_farki)
    return (ton_farki <= tolerans) & (hsv[..., 1] >= en_az_doygunluk) & (hsv[..., 2] >= en_az_parlaklik)


def nesne_bul(maske, en_az_alan=30):
    """Maskedeki piksellerin merkezini, çerçevesini ve alanını bulur.

    Basit kural: maskedeki BÜTÜN pikseller tek bir nesne sayılır. Aynı
    renkte iki nesne varsa merkez ikisinin ortasına düşer. (Nesneleri
    birbirinden ayırmak "bağlı bileşen" bulmayı gerektirir, sonraki adım.)
    Çok az piksel varsa (gürültü) None döner.
    """
    satirlar, sutunlar = np.nonzero(maske)
    alan = len(satirlar)
    if alan < en_az_alan:
        return None
    return {
        "merkez": (float(satirlar.mean()), float(sutunlar.mean())),
        "kutu": (int(satirlar.min()), int(sutunlar.min()), int(satirlar.max()), int(sutunlar.max())),
        "alan": alan,
    }


def cerceve_ciz(r, kutu, merkez, renk=(1.0, 1.0, 0.0)):
    """Resmin kopyasına 2 piksel kalınlığında bir çerçeve ve merkeze bir artı çizer."""
    sonuc = r.copy()
    ust, sol, alt, sag = kutu
    sonuc[ust:ust + 2, sol:sag + 1] = renk           # üst kenar
    sonuc[max(alt - 1, 0):alt + 1, sol:sag + 1] = renk  # alt kenar
    sonuc[ust:alt + 1, sol:sol + 2] = renk           # sol kenar
    sonuc[ust:alt + 1, max(sag - 1, 0):sag + 1] = renk  # sağ kenar

    s, k = int(round(merkez[0])), int(round(merkez[1]))
    boy, en = r.shape[:2]
    sonuc[max(s - 6, 0):min(s + 7, boy), k] = renk   # artının dikey kolu
    sonuc[s, max(k - 6, 0):min(k + 7, en)] = renk    # yatay kolu
    return sonuc
