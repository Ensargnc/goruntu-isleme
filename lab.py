"""Görüntü işleme laboratuvarı: solda orijinal, sağda işlenmiş resim.

Çalıştırma:  python lab.py
"""
import sys

import numpy as np

import islemler
from ornek import ornek_resim
from resim_io import diziden_resme, kaydet, yukle

GOSTERIM = 420  # her resim ekranda en fazla 420x420 gösterilir


def renk_bul_goster(r, ton, tolerans):
    """Aranan renkteki pikselleri olduğu gibi bırakır, diğerlerini soluklaştırır
    ve bulunan nesnenin çevresine çerçeve çizer."""
    maske = islemler.renk_maskesi(r, ton, tolerans)
    soluk = 0.25 * r + 0.15  # bulunmayan yerler: karartılmış ve grileştirilmiş
    sonuc = np.where(maske[..., None], r, soluk)
    nesne = islemler.nesne_bul(maske)
    if nesne is not None:
        sonuc = islemler.cerceve_ciz(sonuc, nesne["kutu"], nesne["merkez"])
    return sonuc


def renk_bul_mesaji(r, ton, tolerans):
    nesne = islemler.nesne_bul(islemler.renk_maskesi(r, ton, tolerans))
    if nesne is None:
        return "Bu renk bulunamadı."
    satir, sutun = nesne["merkez"]
    return f"Merkez: (x={sutun:.0f}, y={satir:.0f})   alan: {nesne['alan']} piksel"

# İşlem tablosu: ad -> (fonksiyon, kaydırıcılar)
# Her kaydırıcı: (ayar_adi, etiket, en_az, en_cok, adim, varsayilan)
# Yeni bir işlem eklemek için buraya bir satır eklemek yeter, pencere kendini buna göre kurar.
ISLEMLER = {
    "Orijinal": (lambda r: r, []),
    "Gri ton": (islemler.gri_ton, []),
    "Parlaklık": (islemler.parlaklik, [("miktar", "Eklenecek miktar", -1, 1, 0.05, 0.2)]),
    "Kontrast": (islemler.kontrast, [("kat", "Kontrast katı", 0, 3, 0.05, 1.5)]),
    "Eşikleme": (lambda r, esik: islemler.esikle(islemler.gri_ton(r), esik),
                 [("esik", "Eşik", 0, 1, 0.01, 0.5)]),
    "Renk bul": (renk_bul_goster, [("ton", "Ton (derece): 0 kırmızı, 60 sarı, 120 yeşil, 240 mavi",
                                    0, 359, 1, 0),
                                   ("tolerans", "Tolerans (derece)", 1, 60, 1, 20)]),
    "Bulanıklaştır": (islemler.bulaniklastir, [("boyut", "Çekirdek boyutu (boyut × boyut)", 1, 21, 2, 5)]),
    # kenar_bul sadece siyahtan beyaza keskin geçişte 1 verir. Fotoğraflardaki
    # yumuşak kenarlar soluk kalır. "Güç" sadece gösterimi parlatır.
    "Kenar bul": (lambda r, on_bulaniklik, guc: np.clip(islemler.kenar_bul(r, on_bulaniklik) * guc, 0, 1),
                  [("on_bulaniklik", "Önce bulanıklaştır (1 = hayır)", 1, 9, 2, 3),
                   ("guc", "Güçlendir (gösterim)", 1, 10, 0.5, 4)]),
}

# Bazı işlemler resmin yanında bir de yazı gösterir
MESAJLAR = {"Renk bul": renk_bul_mesaji}

ACIKLAMALAR = {
    "Orijinal": "Resim, her pikseli için 3 sayıdan (kırmızı, yeşil, mavi) oluşan bir tablodur.",
    "Gri ton": "Her piksel: 0.299·R + 0.587·G + 0.114·B. Göz yeşile en duyarlı olduğu için ağırlığı en büyük.",
    "Parlaklık": "Her sayıya aynı miktar eklenir. 1'i aşan değerler 1'de kalır: açık yerler 'patlar'.",
    "Kontrast": "Değerler orta griden (0.5) uzaklaştırılır: (değer − 0.5) · kat + 0.5",
    "Eşikleme": "Gri değer eşikten büyükse beyaz, değilse siyah. Robot sensörleri de böyle karar verir.",
    "Renk bul": "Renk, RGB yerine HSV ile tarif edilir: ton (renk çemberinde açı), doygunluk, parlaklık. "
                "Tonu aranana yakın, yeterince doygun ve parlak pikseller bulunur. Sarı çerçeve onları kapsar, "
                "artı işareti merkezleri. Robotlar topu böyle takip eder.",
    "Bulanıklaştır": "Konvolüsyon: her piksel, çevresindeki boyut×boyut karenin ortalaması olur. "
                     "Çekirdek büyüdükçe daha bulanık. Gürültüyü azaltır, ayrıntıyı da siler.",
    "Kenar bul": "Sobel çekirdekleri komşu pikseller arasındaki farkı ölçer: fark büyükse kenar (beyaz). "
                 "Resim tanıyan yapay zekâ ağları (CNN) da ilk katmanlarında böyle çekirdekler öğrenir.",
}


def uygula(ad, resim, ayarlar):
    """`ad` işlemini resme verilen ayarlarla uygular."""
    fonksiyon, _ = ISLEMLER[ad]
    return fonksiyon(resim, **ayarlar)


def mesaj(ad, resim, ayarlar):
    """İşlemin resmin altında göstereceği yazı (yoksa boş)."""
    return MESAJLAR[ad](resim, **ayarlar) if ad in MESAJLAR else ""


class LabPenceresi:
    def __init__(self, kok):
        import tkinter as tk

        self.tk = tk
        self.kok = kok
        self.resim = ornek_resim()
        self.sonuc = self.resim
        self.bekleyen = None
        self.kaydiricilar = {}

        kok.title("Görüntü İşleme Laboratuvarı")
        kok.configure(bg="#1e1e1e")

        # --- Üst: iki resim yan yana ---
        resimler = tk.Frame(kok, bg="#1e1e1e")
        resimler.grid(row=0, column=0, padx=10, pady=10)
        self.sol = tk.Label(resimler, bg="#1e1e1e")
        self.sol.grid(row=0, column=0, padx=4)
        self.sag = tk.Label(resimler, bg="#1e1e1e")
        self.sag.grid(row=0, column=1, padx=4)
        tk.Label(resimler, text="Orijinal", fg="#aaa", bg="#1e1e1e").grid(row=1, column=0)
        tk.Label(resimler, text="Sonuç", fg="#aaa", bg="#1e1e1e").grid(row=1, column=1)

        # --- Sağ: işlem seçimi ve kaydırıcılar ---
        panel = tk.Frame(kok, bg="#1e1e1e")
        panel.grid(row=0, column=1, rowspan=2, padx=(0, 10), pady=10, sticky="n")
        tk.Label(panel, text="İşlem", fg="white", bg="#1e1e1e",
                 font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.secili = tk.StringVar(value="Orijinal")
        for ad in ISLEMLER:
            tk.Radiobutton(panel, text=ad, value=ad, variable=self.secili, command=self.islem_degisti,
                           fg="white", bg="#1e1e1e", selectcolor="#333",
                           activebackground="#1e1e1e", activeforeground="white").pack(anchor="w")
        self.ayar_alani = tk.Frame(panel, bg="#1e1e1e")
        self.ayar_alani.pack(anchor="w", fill="x", pady=(10, 0))

        # --- Alt: açıklama, mesaj ve düğmeler ---
        alt = tk.Frame(kok, bg="#1e1e1e")
        alt.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="w")
        self.aciklama = tk.Label(alt, text="", fg="#ccc", bg="#1e1e1e", wraplength=840, justify="left")
        self.aciklama.pack(anchor="w")
        self.mesaj = tk.Label(alt, text="", fg="#7ed321", bg="#1e1e1e", font=("Consolas", 11))
        self.mesaj.pack(anchor="w")
        dugmeler = tk.Frame(alt, bg="#1e1e1e")
        dugmeler.pack(anchor="w", pady=(6, 0))
        tk.Button(dugmeler, text="Resim aç...", command=self.resim_ac).pack(side="left", padx=(0, 6))
        tk.Button(dugmeler, text="Örnek resim", command=self.ornek_ac).pack(side="left", padx=(0, 6))
        tk.Button(dugmeler, text="Sonucu kaydet...", command=self.sonucu_kaydet).pack(side="left")

        self.islem_degisti()

    def islem_degisti(self):
        """Seçilen işleme göre kaydırıcıları yeniden kurar."""
        tk = self.tk
        for parca in self.ayar_alani.winfo_children():
            parca.destroy()
        self.kaydiricilar = {}
        ad = self.secili.get()
        for ayar_adi, etiket, en_az, en_cok, adim, varsayilan in ISLEMLER[ad][1]:
            kaydirici = tk.Scale(self.ayar_alani, label=etiket, from_=en_az, to=en_cok,
                                 resolution=adim, orient="horizontal", length=220,
                                 command=lambda _deger: self.guncelle_istegi(),
                                 fg="white", bg="#1e1e1e", highlightthickness=0, troughcolor="#333")
            kaydirici.set(varsayilan)
            kaydirici.pack(anchor="w")
            self.kaydiricilar[ayar_adi] = kaydirici
        self.aciklama.config(text=ACIKLAMALAR.get(ad, ""))
        self.guncelle()

    def guncelle_istegi(self):
        # Kaydırıcı sürüklenirken saniyede onlarca olay gelir. Hepsini hesaplamak
        # yerine 30 ms bekleyip son değeri hesaplıyoruz.
        if self.bekleyen is not None:
            self.kok.after_cancel(self.bekleyen)
        self.bekleyen = self.kok.after(30, self.guncelle)

    def ayarlar(self):
        return {ad: kaydirici.get() for ad, kaydirici in self.kaydiricilar.items()}

    def guncelle(self):
        self.bekleyen = None
        ad = self.secili.get()
        self.sonuc = uygula(ad, self.resim, self.ayarlar())
        self.mesaj.config(text=mesaj(ad, self.resim, self.ayarlar()))
        self._goster(self.sol, self.resim)
        self._goster(self.sag, self.sonuc)

    def _goster(self, etiket, dizi):
        from PIL import ImageTk

        resim = diziden_resme(dizi)
        resim.thumbnail((GOSTERIM, GOSTERIM))
        foto = ImageTk.PhotoImage(resim)
        etiket.config(image=foto)
        etiket.foto = foto  # referansı tut: yoksa Python resmi siler ve ekranda boş kalır

    def resim_ac(self):
        from tkinter import filedialog, messagebox

        yol = filedialog.askopenfilename(
            title="Resim seç",
            filetypes=[("Resimler", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("Hepsi", "*.*")])
        if not yol:
            return
        try:
            self.resim = yukle(yol)
        except OSError as hata:
            messagebox.showerror("Açılamadı", f"Bu dosya resim olarak açılamadı:\n{hata}")
            return
        self.guncelle()

    def ornek_ac(self):
        self.resim = ornek_resim()
        self.guncelle()

    def sonucu_kaydet(self):
        from tkinter import filedialog

        yol = filedialog.asksaveasfilename(title="Sonucu kaydet", defaultextension=".png",
                                           filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if yol:
            kaydet(self.sonuc, yol)
            self.mesaj.config(text=f"Kaydedildi: {yol}")


def main():
    import tkinter as tk

    kok = tk.Tk()
    LabPenceresi(kok)
    kok.mainloop()
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
