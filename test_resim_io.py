"""resim_io.py ve ornek.py için testler."""
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from ornek import ornek_resim
from resim_io import kaydet, yukle


class TestResimIO(unittest.TestCase):
    def setUp(self):
        self._gecici = tempfile.TemporaryDirectory()
        self.klasor = self._gecici.name

    def tearDown(self):
        self._gecici.cleanup()

    def yol(self, ad):
        return os.path.join(self.klasor, ad)

    def test_yukle_gri_alfa_ve_buyuk(self):
        Image.new("L", (30, 20), 128).save(self.yol("gri.png"))
        Image.new("RGBA", (30, 20), (255, 0, 0, 100)).save(self.yol("alfa.png"))
        Image.new("RGB", (2000, 1000), (0, 0, 255)).save(self.yol("buyuk.png"))
        for ad in ["gri.png", "alfa.png"]:
            r = yukle(self.yol(ad))
            self.assertEqual(r.shape, (20, 30, 3))
            self.assertTrue(r.min() >= 0.0 and r.max() <= 1.0)
        self.assertAlmostEqual(yukle(self.yol("gri.png"))[0, 0, 1], 128 / 255)
        self.assertEqual(yukle(self.yol("buyuk.png")).shape, (300, 600, 3))

    def test_yukle_16_bit_gri(self):
        # 16 bitlik gri PNG'de değerler 0-65535 arasıdır. Yarı parlak bir resim
        # yarı parlak açılmalı, bembeyaz değil.
        dizi = np.full((20, 30), 32768, dtype=np.uint16)
        Image.fromarray(dizi).save(self.yol("gri16.png"))
        r = yukle(self.yol("gri16.png"))
        self.assertEqual(r.shape, (20, 30, 3))
        self.assertAlmostEqual(r[0, 0, 0], 0.5, delta=0.01)

    def test_yukle_exif_yonu(self):
        # Telefonlar fotoğrafı yan yatık kaydedip "6 = 90° döndür" etiketi koyar
        resim = Image.new("RGB", (20, 40), (0, 255, 0))
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation
        resim.save(self.yol("telefon.jpg"), exif=exif)
        self.assertEqual(yukle(self.yol("telefon.jpg")).shape, (20, 40, 3))

    def test_kaydet_ve_geri_oku(self):
        r = np.random.default_rng(0).random((10, 12, 3))
        kaydet(r, self.yol("sonuc.png"))
        np.testing.assert_allclose(yukle(self.yol("sonuc.png")), r, atol=1 / 255)
        kaydet(r[:, :, 0], self.yol("gri_sonuc.png"))  # gri dizi de kaydedilebilmeli
        self.assertEqual(yukle(self.yol("gri_sonuc.png")).shape, (10, 12, 3))

    def test_ornek_resim(self):
        r = ornek_resim()
        self.assertEqual(r.shape, (400, 600, 3))
        self.assertTrue(r.min() >= 0.0 and r.max() <= 1.0)
        merkez = r[200, 150]  # kırmızı dairenin merkezi
        self.assertGreater(merkez[0], 0.8)
        self.assertLess(merkez[1], 0.3)


if __name__ == "__main__":
    unittest.main()
