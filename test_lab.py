"""lab.py için testler: her işlem, varsayılan ayarlarla çalışabilmeli."""
import unittest

import numpy as np

from lab import ISLEMLER, uygula
from ornek import ornek_resim


class TestUygula(unittest.TestCase):
    def test_uygula_her_islem(self):
        resim = ornek_resim(100, 150)
        for ad, (_, ayar_tanimlari) in ISLEMLER.items():
            with self.subTest(islem=ad):
                ayarlar = {t[0]: t[5] for t in ayar_tanimlari}
                sonuc = uygula(ad, resim, ayarlar)
                self.assertIn(sonuc.ndim, (2, 3))
                self.assertEqual(sonuc.shape[:2], (100, 150))
                self.assertTrue(sonuc.min() >= 0.0 and sonuc.max() <= 1.0)

    def test_renk_bul_mesaji(self):
        from lab import mesaj

        self.assertIn("Merkez", mesaj("Renk bul", ornek_resim(), {"ton": 0, "tolerans": 20}))
        self.assertIn("bulunamadı", mesaj("Renk bul", ornek_resim(), {"ton": 300, "tolerans": 20}))
        self.assertEqual(mesaj("Gri ton", ornek_resim(), {}), "")

    def test_kenar_guclendirme(self):
        # Fotoğraflardaki yumuşak kenarlar soluk kalır; "güç" onları görünür yapar
        resim = ornek_resim(100, 150)
        zayif = uygula("Kenar bul", resim, {"on_bulaniklik": 1, "guc": 1})
        guclu = uygula("Kenar bul", resim, {"on_bulaniklik": 1, "guc": 3})
        soluk = (zayif > 0) & (zayif < 0.3)
        np.testing.assert_allclose(guclu[soluk], 3 * zayif[soluk])
        self.assertLessEqual(guclu.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
