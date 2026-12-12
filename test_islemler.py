"""islemler.py için testler."""
import unittest

import numpy as np

from islemler import (cerceve_ciz, esikle, gri_ton, kontrast, nesne_bul, parlaklik, renk_maskesi,
                      rgb_den_hsv)
from ornek import ornek_resim


def tek_renk(r, g, b, boy=4, en=5):
    """Her pikseli aynı renkte küçük bir resim."""
    resim = np.zeros((boy, en, 3))
    resim[:, :] = (r, g, b)
    return resim


class TestTemel(unittest.TestCase):
    def test_gri_ton_agirliklar(self):
        self.assertAlmostEqual(gri_ton(tek_renk(1, 0, 0))[0, 0], 0.299)
        self.assertAlmostEqual(gri_ton(tek_renk(0, 1, 0))[0, 0], 0.587)
        self.assertAlmostEqual(gri_ton(tek_renk(1, 1, 1))[0, 0], 1.0)
        self.assertEqual(gri_ton(tek_renk(1, 1, 1)).shape, (4, 5))

    def test_parlaklik_kirpar(self):
        self.assertAlmostEqual(parlaklik(tek_renk(0.9, 0.9, 0.9), 0.3)[0, 0, 0], 1.0)
        self.assertAlmostEqual(parlaklik(tek_renk(0.1, 0.1, 0.1), -0.3)[0, 0, 0], 0.0)
        self.assertAlmostEqual(parlaklik(tek_renk(0.5, 0.5, 0.5), 0.2)[0, 0, 0], 0.7)

    def test_kontrast_orta_gri_sabit(self):
        for kat in [0, 0.5, 1, 2, 3]:
            self.assertAlmostEqual(kontrast(tek_renk(0.5, 0.5, 0.5), kat)[0, 0, 0], 0.5)
        self.assertAlmostEqual(kontrast(tek_renk(0.9, 0.1, 0.5), 0)[0, 0, 1], 0.5)
        self.assertAlmostEqual(kontrast(tek_renk(0.75, 0.6, 0.5), 2)[0, 0, 0], 1.0)
        self.assertAlmostEqual(kontrast(tek_renk(0.75, 0.6, 0.5), 2)[0, 0, 1], 0.7)

    def test_esikle(self):
        np.testing.assert_array_equal(esikle(np.array([[0.2, 0.6]]), 0.5), [[0.0, 1.0]])

    def test_girdi_degismez(self):
        resim = tek_renk(0.3, 0.6, 0.9)
        kopya = resim.copy()
        gri_ton(resim)
        parlaklik(resim, 0.5)
        kontrast(resim, 2)
        np.testing.assert_array_equal(resim, kopya)


class TestRenk(unittest.TestCase):
    def test_saf_renklerin_tonu(self):
        for (r, g, b), ton in [((1, 0, 0), 0), ((1, 1, 0), 60), ((0, 1, 0), 120),
                               ((0, 1, 1), 180), ((0, 0, 1), 240), ((1, 0, 1), 300)]:
            with self.subTest(renk=(r, g, b)):
                hsv = rgb_den_hsv(tek_renk(r, g, b))[0, 0]
                self.assertAlmostEqual(hsv[0], ton)
                self.assertAlmostEqual(hsv[1], 1.0)  # saf renk: tam doygun
                self.assertAlmostEqual(hsv[2], 1.0)

    def test_gri_doygunlugu_sifir(self):
        hsv = rgb_den_hsv(tek_renk(0.4, 0.4, 0.4))[0, 0]
        self.assertAlmostEqual(hsv[1], 0.0)
        self.assertAlmostEqual(hsv[2], 0.4)
        self.assertEqual(rgb_den_hsv(tek_renk(0, 0, 0))[0, 0, 1], 0.0)  # siyahta sıfıra bölme yok

    def test_ton_donguseldir(self):
        # Kırmızı 0° ile 360°'nin ikisi de: 350° aranınca 5°'lik renk de bulunmalı
        resim = np.zeros((1, 2, 3))
        resim[0, 0] = (1.0, 0.0, 0.0833)   # yaklaşık 355°
        resim[0, 1] = (1.0, 0.0833, 0.0)   # yaklaşık 5°
        maske = renk_maskesi(resim, 350, tolerans=20)
        np.testing.assert_array_equal(maske, [[True, True]])

    def test_ornek_resimde_kirmizi_daire_bulunur(self):
        bulunan = nesne_bul(renk_maskesi(ornek_resim(), 0))
        satir, sutun = bulunan["merkez"]
        self.assertLess(abs(satir - 200), 3)
        self.assertLess(abs(sutun - 150), 3)
        self.assertGreater(bulunan["alan"], 3.14 * 65 ** 2)

    def test_olmayan_renk_none(self):
        self.assertIsNone(nesne_bul(renk_maskesi(ornek_resim(), 300)))  # mor yok

    def test_cerceve_ciz(self):
        resim = np.zeros((20, 30, 3))
        sonuc = cerceve_ciz(resim, (5, 6, 14, 20), (10, 13), renk=(1, 1, 0))
        np.testing.assert_array_equal(sonuc[5, 10], (1, 1, 0))   # üst kenar
        np.testing.assert_array_equal(sonuc[9, 20], (1, 1, 0))   # sağ kenar
        np.testing.assert_array_equal(sonuc[10, 13], (1, 1, 0))  # merkezdeki artı
        np.testing.assert_array_equal(sonuc[0, 0], (0, 0, 0))    # dışarısı değişmez
        self.assertEqual(resim.sum(), 0)                          # girdi değişmez


if __name__ == "__main__":
    unittest.main()
