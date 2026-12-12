"""Fotoğrafın olmasa da deneyebilmen için bir örnek resim üretir.

Resmi de sayılarla çiziyoruz: her pikselin şeklin içinde olup olmadığını
bir formülle kontrol edip o piksellere renk veriyoruz.
"""
import numpy as np


def ornek_resim(boy=400, en=600):
    """Degrade arka plan üzerinde kırmızı daire, yeşil kare ve mavi üçgen."""
    # Her pikselin konumu, resmin boyuna ve enine göre 0-1 arasında
    satir, sutun = np.mgrid[0:boy, 0:en]
    y = satir / boy
    x = sutun / en

    # Arka plan: soldan sağa koyu griden açık griye geçen hafif mavimsi bir degrade
    resim = np.zeros((boy, en, 3))
    resim[..., 0] = 0.25 + 0.5 * x
    resim[..., 1] = 0.25 + 0.5 * x
    resim[..., 2] = 0.30 + 0.5 * x

    # Kırmızı daire: merkeze uzaklığı yarıçaptan küçük olan pikseller
    daire = (y - 0.5) ** 2 + ((x - 0.25) * en / boy) ** 2 < 0.175 ** 2
    resim[daire] = (0.9, 0.1, 0.1)

    # Yeşil kare
    kare = (np.abs(y - 0.5) < 0.17) & (np.abs(x - 0.55) < 0.11)
    resim[kare] = (0.1, 0.75, 0.2)

    # Mavi üçgen: tepesi yukarıda, aşağı indikçe genişliyor
    alt, ust = 0.75, 0.25
    yukseklik = (y - ust) / (alt - ust)  # üçgenin içinde 0 (tepe) ile 1 (taban) arası
    ucgen = (yukseklik >= 0) & (yukseklik <= 1) & (np.abs(x - 0.83) < 0.1 * yukseklik)
    resim[ucgen] = (0.15, 0.3, 0.9)

    return resim
