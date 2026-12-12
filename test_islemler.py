"""islemler.py için testler."""
import unittest

import numpy as np

from islemler import esikle, gri_ton, kontrast, parlaklik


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


if __name__ == "__main__":
    unittest.main()
