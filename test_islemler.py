"""islemler.py için testler."""
import unittest

import numpy as np

from islemler import (bulaniklastir, cerceve_ciz, esikle, gri_ton, kenar_bul, konvolusyon, kontrast,
                      nesne_bul, parlaklik, renk_maskesi, rgb_den_hsv)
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


class TestKonvolusyon(unittest.TestCase):
    def setUp(self):
        self.gri = np.random.default_rng(0).random((12, 15))

    def test_birim_cekirdek_degistirmez(self):
        birim = np.zeros((3, 3))
        birim[1, 1] = 1
        np.testing.assert_allclose(konvolusyon(self.gri, birim), self.gri)

    def test_kaydirma_cekirdegi_ve_ters_cevirme(self):
        # Gerçek konvolüsyonda çekirdek ters çevrilir: [0 0 1] çekirdeği
        # resmi bir piksel SAĞA kaydırır (sonuc[x] = gri[x - 1])
        cekirdek = np.array([[0.0, 0.0, 1.0]])
        sonuc = konvolusyon(self.gri, cekirdek)
        np.testing.assert_allclose(sonuc[:, 1:], self.gri[:, :-1])

    def test_cikti_boyutu_ayni(self):
        self.assertEqual(konvolusyon(self.gri, np.ones((5, 5)) / 25).shape, (12, 15))

    def test_duz_resim_bulaniklasinca_ayni_kalir(self):
        duz = np.full((10, 10, 3), 0.4)
        np.testing.assert_allclose(bulaniklastir(duz, 5), duz)  # kenarlarda da (yapay çizgi yok)

    def test_bulaniklastirma_ortalamayi_korur(self):
        self.assertAlmostEqual(bulaniklastir(self.gri, 3)[3:-3, 3:-3].mean(),
                               self.gri[3:-3, 3:-3].mean(), delta=0.02)
        self.assertLess(bulaniklastir(self.gri, 5).std(), self.gri.std())  # gürültü azalır

    def test_ayrilabilir_bulaniklik_iki_boyutluyla_ayni(self):
        # Satırları sonra sütunları bulanıklaştırmak, tek seferde 2 boyutlu
        # bulanıklaştırmayla birebir aynı sonucu vermeli
        for boyut in [3, 7]:
            dogrudan = konvolusyon(self.gri, np.ones((boyut, boyut)) / boyut ** 2)
            np.testing.assert_allclose(bulaniklastir(self.gri, boyut), dogrudan)

    def test_buyuk_bulaniklik_hizli(self):
        import time

        resim = np.random.default_rng(1).random((400, 600, 3))
        baslangic = time.perf_counter()
        bulaniklastir(resim, 21)
        self.assertLess(time.perf_counter() - baslangic, 0.4)  # kaydırıcı takılmasın

    def test_duz_resimde_kenar_yok(self):
        np.testing.assert_allclose(kenar_bul(tek_renk(0.3, 0.6, 0.9, 10, 10)), 0.0)

    def test_dikey_sinirda_kenar(self):
        resim = np.zeros((10, 10, 3))
        resim[:, 5:] = 1.0  # sol yarı siyah, sağ yarı beyaz
        kenar = kenar_bul(resim)
        self.assertTrue((kenar[:, 4:6] > 0.5).all())   # sınırın iki yanı
        # Sınırdan uzakta kenar yok. Tam 0 yerine "çok küçük" diyoruz: 0.299+0.587+0.114
        # bilgisayarda tam 1 değil 0.9999999999999999 çıkar, artık 1e-17 kalabilir.
        self.assertTrue((kenar[:, :3] < 1e-9).all())
        self.assertTrue((kenar[:, 7:] < 1e-9).all())
        self.assertTrue(kenar.max() <= 1.0)


if __name__ == "__main__":
    unittest.main()
