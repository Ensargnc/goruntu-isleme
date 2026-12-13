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
    Sayısal değeri aynı olan (ör. üçü de 1.0) yeşil bize kırmızıdan, kırmızı
    da maviden daha parlak görünür. Bu ağırlıklar (televizyon standardından gelir) bunu taklit eder.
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


# ---------------------------------------------------------------------------
# KONVOLÜSYON
# Küçük bir sayı tablosunu (çekirdek, ör. 3x3) resmin her pikselinin üstüne
# koyup, altındaki piksellerle çarpıp toplarız. Sonuç o pikselin yeni değeri.
# Çekirdek ne olursa sonuç da o olur:
#   - hepsi 1/9 olan 3x3 çekirdek: komşuların ortalaması -> bulanıklaştırma
#   - bir yanı eksi, öbür yanı artı çekirdek: komşular arasındaki fark -> kenar
# Yapay zekâda resim tanıyan ağlar (CNN) da bunu yapar. Tek farkları,
# çekirdeklerdeki sayıları elle seçmek yerine eğitimle öğrenmeleri.
# ---------------------------------------------------------------------------

def konvolusyon(gri, cekirdek):
    """Gri resmi çekirdekle konvolüsyona sokar. Çıktı girdiyle aynı boyuttadır.

    Kenardaki piksellerin dışarıda komşusu yok. Resmi kenar pikselleri
    tekrarlanarak genişletiyoruz (np.pad, mode="edge"). Sıfırla doldursaydık
    resmin çevresinde sahte bir siyah çerçeve olur ve kenar bulma orada
    olmayan bir kenar görürdü.
    """
    # Matematikteki gerçek konvolüsyonda çekirdek ters çevrilir. (Çevirmeseydik
    # buna "korelasyon" denirdi. Simetrik çekirdeklerde fark yok.)
    k = cekirdek[::-1, ::-1]
    kb, ke = k.shape
    genis = np.pad(gri, ((kb // 2, kb // 2), (ke // 2, ke // 2)), mode="edge")
    boy, en = gri.shape

    # Döngüyü pikseller üzerinde değil (360.000 tur), çekirdeğin hücreleri
    # üzerinde kuruyoruz (3x3 için 9 tur). Her turda bütün resmi o hücrenin
    # katsayısıyla çarpılmış ve bir miktar kaydırılmış haliyle topluyoruz.
    sonuc = np.zeros((boy, en))
    for i in range(kb):
        for j in range(ke):
            sonuc += k[i, j] * genis[i:i + boy, j:j + en]
    return sonuc


def _kanal_kanal(r, islem):
    """Renkli resimde işlemi her kanala (R, G, B) ayrı uygular."""
    if r.ndim == 2:
        return islem(r)
    return np.stack([islem(r[..., c]) for c in range(r.shape[-1])], axis=-1)


def bulaniklastir(r, boyut):
    """Her pikseli, çevresindeki boyut x boyut karelik bölgenin ortalaması yapar.

    Büyük boyut = daha bulanık. Gürültüyü (rastgele parazit) azaltır, ama
    ayrıntıyı da siler.
    """
    boyut = int(round(boyut))
    if boyut % 2 == 0:
        boyut += 1  # tek sayı olsun ki çekirdeğin tam bir ortası olsun
    # HIZ HİLESİ: kutu çekirdeği "ayrılabilir". boyut x boyut'luk ortalama,
    # önce yatayda (1 x boyut) sonra dikeyde (boyut x 1) ortalama almakla
    # birebir aynıdır. 21x21 için tur sayısı 441'den 21 + 21 = 42'ye iner.
    yatay = np.ones((1, boyut)) / boyut
    dikey = np.ones((boyut, 1)) / boyut
    return np.clip(_kanal_kanal(r, lambda kanal: konvolusyon(konvolusyon(kanal, yatay), dikey)),
                   0.0, 1.0)


# Sobel çekirdekleri: soldan sağa (x) ve yukarıdan aşağı (y) parlaklık farkı.
# Ortadaki satıra/sütuna 2 ağırlık verilir, böylece hem fark alınır hem de
# hafifçe yumuşatılır (gürültüye karşı).
SOBEL_X = np.array([[-1.0, 0.0, 1.0],
                    [-2.0, 0.0, 2.0],
                    [-1.0, 0.0, 1.0]])
SOBEL_Y = SOBEL_X.T


def kenar_bul(r, on_bulaniklik=1):
    """Parlaklığın hızlı değiştiği yerleri (kenarları) beyaz gösterir.

    gx: yatay değişim, gy: dikey değişim. Toplam değişim, Pisagor teoremiyle
    sqrt(gx² + gy²) olur. Siyahtan beyaza düz (yatay ya da dikey) keskin bir
    sınırda bu değer 4 çıkar. 4'e bölüp 0-1 arasına getiriyoruz. Çapraz
    sınırlarda biraz daha büyük çıkabilir (4.5 civarı), onu 1'de kırpıyoruz.
    Önce biraz bulanıklaştırmak, fotoğraftaki gürültünün kenar sanılmasını önler.
    """
    gri = gri_ton(r) if r.ndim == 3 else r
    if on_bulaniklik > 1:
        gri = bulaniklastir(gri, on_bulaniklik)
    gx = konvolusyon(gri, SOBEL_X)
    gy = konvolusyon(gri, SOBEL_Y)
    return np.clip(np.hypot(gx, gy) / 4.0, 0.0, 1.0)
