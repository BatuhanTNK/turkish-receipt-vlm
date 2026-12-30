from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import ImageFont

# ---------------------------------------------------------------------------
# Authentic Turkish Merchant Catalogs
# ---------------------------------------------------------------------------

CITIES_DISTRICTS: List[Tuple[str, str, str]] = [
    ("İstanbul", "Kadıköy", "KADIKÖY V.D."),
    ("İstanbul", "Beşiktaş", "BEŞİKTAŞ V.D."),
    ("İstanbul", "Üsküdar", "ÜSKÜDAR V.D."),
    ("İstanbul", "Şişli", "MECİDİYEKÖY V.D."),
    ("Ankara", "Çankaya", "ÇANKAYA V.D."),
    ("Ankara", "Yenimahalle", "YENİMAHALLE V.D."),
    ("İzmir", "Karşıyaka", "KARŞIYAKA V.D."),
    ("İzmir", "Bornova", "BORNOVA V.D."),
    ("Bursa", "Nilüfer", "NİLÜFER V.D."),
    ("Antalya", "Muratpaşa", "ANTALYA KURUMLAR V.D."),
    ("Kocaeli", "İzmit", "ALEMDAR V.D."),
    ("Konya", "Selçuklu", "SELÇUKLU V.D."),
]

STREETS = [
    "Atatürk Cad.",
    "Cumhuriyet Blv.",
    "İstiklal Mah. Bağdat Cad.",
    "Gazi Mustafa Kemal Blv.",
    "Fatih Sultan Mehmet Cad.",
    "Şehitler Cad.",
    "Barbaros Blv.",
    "Mithatpaşa Cad.",
]

MERCHANTS_BY_TYPE: Dict[str, List[str]] = {
    "market_fisi": [
        "Yıldız Süpermarket Gıda A.Ş.",
        "Anadolu Taze Market Ltd. Şti.",
        "Marmara Hipermarket San. Tic. A.Ş.",
        "Ege Birlik Marketçilik A.Ş.",
        "Boğaziçi Gıda Perakende A.Ş.",
        "Körfez Seçkin Market Ltd. Şti.",
        "Toros Halk Pazarı A.Ş.",
    ],
    "restoran_kafe": [
        "Pera Kahve & Fırın İşletmeleri Ltd.",
        "Gaziantep Sofrası Lokanta A.Ş.",
        "Moda Artisan Cafe & Roastery",
        "Anadolu Kebap ve Pide Salonu",
        "Karaköy Lezzet Durağı Ltd. Şti.",
        "Sahil Çay Evi ve Bistro",
    ],
    "akaryakit_fisi": [
        "Opetiş Marmara Akaryakıt A.Ş.",
        "Anadolu Petrol Ürünleri Tic. A.Ş.",
        "Kuzey Enerji İstasyonları Ltd. Şti.",
        "Yolboyu Akaryakıt ve LPG A.Ş.",
    ],
    "eczane_fisi": [
        "Şifa Eczanesi",
        "Güneş Eczanesi",
        "Çınar Sağlık Eczanesi",
        "Kardelen Eczanesi",
        "Marmara Eczanesi",
    ],
    "e_fatura": [
        "BulutTech Bilişim ve Yazılım A.Ş.",
        "Kuzey Lojistik ve Taşımacılık A.Ş.",
        "Mavi Ofis Kırtasiye ve Teknoloji Ltd.",
        "Anka Danışmanlık Hizmetleri A.Ş.",
        "Ege Endüstriyel Tedarik San. Tic. A.Ş.",
        "Dora Dijital Medya ve Pazarlama Ltd.",
    ],
}

BUYER_COMPANIES: List[str] = [
    "Atlas Yazılım Mühendislik A.Ş.",
    "Vadi Otomotiv Yedek Parça Ltd. Şti.",
    "Boğaziçi Finans Teknolojileri A.Ş.",
    "Zirve Yapı ve İnşaat San. A.Ş.",
    "Deniz E-Ticaret ve Perakende Ltd.",
    "Orta Anadolu Gıda Dağıtım A.Ş.",
]

# Each item: (display_name, min_unit_price, max_unit_price, kdv_rate, allows_multi_qty)
ITEMS_BY_TYPE: Dict[str, List[Tuple[str, float, float, int, bool]]] = {
    "market_fisi": [
        ("TAM YAĞLI SÜT 1L", 32.50, 48.90, 1, True),
        ("YARIM YAĞLI SÜT 1L", 28.50, 42.00, 1, True),
        ("EKMEK 200G", 10.00, 15.00, 1, True),
        ("TAM BUĞDAY EKMEĞİ", 24.00, 39.50, 1, True),
        ("SÜZME YOĞURT 500G", 52.00, 79.90, 1, True),
        ("DOĞAL YOĞURT 1KG", 49.00, 74.50, 1, True),
        ("BEYAZ PEYNİR 500G", 115.00, 189.00, 1, False),
        ("ESKİ KAŞAR PEYNİRİ 350G", 135.00, 215.00, 1, False),
        ("KÖY YUMURTASI 15Lİ", 75.00, 129.00, 1, False),
        ("TEREYAĞI 250G", 98.00, 159.00, 1, False),
        ("ZEYTİNYAĞI SIZMA 1L", 265.00, 445.00, 1, False),
        ("AYÇİÇEK YAĞI 2L", 135.00, 199.00, 1, False),
        ("BALDO PİRİNÇ 1KG", 58.00, 89.00, 1, False),
        ("KIRMIZI MERCİMEK 1KG", 44.00, 69.00, 1, False),
        ("PİLAVLIK BULGUR 1KG", 28.00, 46.00, 1, False),
        ("SPAGETTİ MAKARNA 500G", 18.50, 32.00, 1, True),
        ("TOZ ŞEKER 1KG", 36.00, 52.00, 1, False),
        ("RİZE ÇAYI 500G", 95.00, 148.00, 1, False),
        ("TÜRK KAHVESİ 100G", 39.50, 64.00, 1, True),
        ("DOMATES SALÇASI 830G", 42.00, 68.00, 1, False),
        ("KURU FASULYE 1KG", 65.00, 98.00, 1, False),
        ("YULAF EZMESİ 500G", 34.50, 59.00, 1, True),
        ("SİYAH ZEYTİN 500G", 89.00, 149.00, 1, False),
        ("İTHAL MUZ 1KG", 69.00, 99.00, 1, False),
        ("ELMA STARKING KG", 39.00, 65.00, 1, False),
        ("DOMATES SALKIM KG", 32.00, 68.00, 1, False),
        ("SALATALIK KG", 29.00, 54.00, 1, False),
        ("PATATES KG", 18.00, 34.00, 1, False),
        ("KURU SOĞAN KG", 16.00, 29.00, 1, False),
        ("TAVUK GÖĞSÜ 750G", 118.00, 169.00, 1, False),
        ("DANA KIYMA 500G", 225.00, 325.00, 1, False),
        ("SU 1.5L", 12.00, 22.00, 1, True),
        ("MADEN SUYU 6LI", 36.00, 59.00, 1, True),
        ("BİSKÜVİ PETİBÖR 175G", 18.00, 29.00, 1, True),
        ("SÜTLÜ ÇİKOLATA 80G", 28.00, 49.00, 1, True),
        ("BULAŞIK DETERJANI 750ML", 59.00, 98.00, 20, False),
        ("ÇAMAŞIR DETERJANI 3KG", 165.00, 289.00, 20, False),
        ("KAĞIT HAVLU 6LI", 78.00, 139.00, 20, False),
        ("TUVALET KAĞIDI 12Lİ", 115.00, 195.00, 20, False),
        ("ŞAMPUAN 400ML", 95.00, 169.00, 20, False),
        ("DİŞ MACUNU 75ML", 65.00, 129.00, 20, False),
        ("SIVI SABUN 500ML", 42.00, 79.00, 20, False),
        ("POŞET", 0.25, 0.50, 20, True),
    ],
    "restoran_kafe": [
        ("FİLTRE KAHVE", 75.00, 125.00, 10, True),
        ("AMERICANO", 85.00, 135.00, 10, True),
        ("CAFFE LATTE", 95.00, 155.00, 10, True),
        ("TÜRK KAHVESİ", 55.00, 95.00, 10, True),
        ("DEMLEME ÇAY", 22.00, 45.00, 10, True),
        ("SICAK ÇİKOLATA", 90.00, 145.00, 10, False),
        ("LIMONATA EV YAPIMI", 75.00, 125.00, 10, True),
        ("SAN SEBASTIAN CHEESECAKE", 145.00, 240.00, 10, False),
        ("TEREYAĞLI KRUVASAN", 75.00, 125.00, 10, True),
        ("KAŞARLI TOST", 95.00, 155.00, 10, True),
        ("MERCİMEK ÇORBASI", 85.00, 135.00, 10, True),
        ("EZOGELİN ÇORBASI", 85.00, 135.00, 10, False),
        ("ADANA KEBAP PORSİYON", 285.00, 440.00, 10, True),
        ("URFA KEBAP PORSİYON", 275.00, 425.00, 10, False),
        ("IZGARA KÖFTE", 245.00, 380.00, 10, True),
        ("TAVUK ŞİŞ", 215.00, 330.00, 10, True),
        ("LAHMACUN", 75.00, 130.00, 10, True),
        ("KIYMALI PİDE", 195.00, 295.00, 10, False),
        ("ÇOBAN SALATA", 85.00, 135.00, 10, False),
        ("AYRAN", 30.00, 55.00, 10, True),
        ("ŞALGAM SUYU", 35.00, 60.00, 10, False),
        ("SU 500ML", 15.00, 35.00, 10, True),
        ("KÜNEFE", 165.00, 260.00, 10, False),
        ("FISTIKLI BAKLAVA PORS.", 175.00, 290.00, 10, False),
    ],
    "akaryakit_fisi": [
        ("KURŞUNSUZ 95 (LT)", 41.50, 49.90, 20, False),
        ("MOTORİN EURODIESEL (LT)", 42.00, 50.80, 20, False),
        ("OTO LPG (LT)", 22.50, 28.90, 20, False),
        ("CAM SUYU 5L", 95.00, 165.00, 20, False),
        ("ARAÇ YIKAMA JETON", 60.00, 120.00, 20, True),
        ("MOTOR YAĞI 1L", 290.00, 480.00, 20, False),
        ("KAHVE OTOMAT", 35.00, 65.00, 10, True),
        ("SU 1.5L", 18.00, 32.00, 1, True),
    ],
    "eczane_fisi": [
        ("AĞRI KESİCİ TABLET 20Lİ", 48.00, 115.00, 10, True),
        ("C VİTAMİNİ EFERVESAN", 125.00, 265.00, 10, False),
        ("VİTAMİN D3 DAMLA", 145.00, 290.00, 10, False),
        ("BOĞAZ PASTİLİ", 75.00, 145.00, 10, True),
        ("BURUN SPREYİ", 95.00, 185.00, 10, False),
        ("YARA BANDI 20Lİ", 35.00, 75.00, 10, True),
        ("GÜNEŞ KREMİ SPF50 50ML", 390.00, 780.00, 20, False),
        ("NEMLENDİRİCİ KREM 100ML", 220.00, 460.00, 20, False),
        ("EL DEZENFEKTANI 100ML", 45.00, 89.00, 20, False),
        ("DİŞ İPİ 50M", 85.00, 155.00, 20, False),
        ("ATEŞ ÖLÇER DİJİTAL", 165.00, 340.00, 10, False),
        ("MAGNEZYUM KOMPLEKS", 260.00, 520.00, 10, False),
    ],
    "e_fatura": [
        ("Bulut Sunucu Barındırma Hizmeti (Aylık)", 1850.00, 6500.00, 20, True),
        ("Yazılım Geliştirme Danışmanlığı (Saat)", 950.00, 2400.00, 20, True),
        ("Kurumsal Bakım ve Destek Paket Hizmeti", 2500.00, 8900.00, 20, False),
        ("Şehirlerarası Kargo Gönderim Bedeli", 145.00, 480.00, 20, True),
        ("A4 Fotokopi Kağıdı 80g (Koli)", 520.00, 890.00, 20, True),
        ("Lazer Yazıcı Toneri (Siyah)", 780.00, 1850.00, 20, True),
        ("Ergonomik Ofis Koltuğu", 3400.00, 7200.00, 20, True),
        ("Dizüstü Bilgisayar Standı (Alüminyum)", 650.00, 1450.00, 20, True),
        ("USB-C Çoklayıcı Hub 7-in-1", 890.00, 1750.00, 20, True),
        ("SSL Güvenlik Sertifikası (Yıllık)", 1200.00, 3500.00, 20, False),
        ("Dijital Reklam Yönetimi Hizmeti", 4500.00, 14000.00, 20, False),
        ("Kurumsal Eğitim ve Workshop Hizmeti", 3800.00, 11500.00, 20, False),
        ("Gıda Kumanya Paketi (Standart)", 450.00, 850.00, 1, True),
        ("Medikal Sarf Malzeme Seti", 320.00, 980.00, 10, True),
    ],
}

# ---------------------------------------------------------------------------
# Cross-Platform Font Loader (Windows + Linux/Colab with full Turkish glyphs)
# ---------------------------------------------------------------------------

_MONO_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]

_MONO_BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
]

_SANS_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

_SANS_BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _pick_first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def find_fonts() -> Dict[str, str]:
    """Return paths to monospace and sans-serif fonts supporting Turkish characters."""
    mono = _pick_first_existing(_MONO_CANDIDATES)
    mono_b = _pick_first_existing(_MONO_BOLD_CANDIDATES) or mono
    sans = _pick_first_existing(_SANS_CANDIDATES) or mono
    sans_b = _pick_first_existing(_SANS_BOLD_CANDIDATES) or sans or mono_b

    if not mono:
        mono = sans
    if not mono_b:
        mono_b = mono

    return {
        "mono": str(mono) if mono else "",
        "mono_bold": str(mono_b) if mono_b else "",
        "sans": str(sans) if sans else "",
        "sans_bold": str(sans_b) if sans_b else "",
    }


def load_font(font_path: str, size: int) -> ImageFont.ImageFont:
    if font_path and Path(font_path).exists():
        return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()
