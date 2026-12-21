# Segmentasi Listing Airbnb NYC: K-Prototypes vs Gower–PAM

Final Project Unsupervised Machine Learning (USML) · S1-SADA · Gasal 2026/2027

## Tujuan proyek

Mengelompokkan listing Airbnb di New York City berdasarkan karakteristik penawarannya, lalu membandingkan dua metode clustering untuk data campuran (numerik dan kategorik) dan memilih solusi yang paling sesuai dengan tujuan analisis.

**Pertanyaan analisis:** Bagaimana listing Airbnb NYC terbagi menjadi segmen berdasarkan harga, tipe kamar, minimum menginap, dan ketersediaan, serta bagaimana wilayah, aktivitas ulasan, dan skala host berbeda antarsegmen?

| | |
|---|---|
| Unit observasi | 1 baris = 1 listing Airbnb (48.884 listing setelah pembersihan) |
| Fitur clustering | `price`, `minimum_nights`, `availability_365` (numerik), `room_type` (kategorik) |
| Variabel profiling | `neighbourhood_group`, `reviews_per_month`, `calculated_host_listings_count` |
| Metode yang dibandingkan | Gower Distance + PAM (k-medoids) dan K-Prototypes (inisialisasi Cao dan Huang) |
| Hasil | **K-Prototypes (Huang, gamma = 2, k = 5)**: 5 segmen listing |

**Ringkasan hasil**

- Lima segmen: kamar privat ketersediaan rendah (30,6%), kamar privat ketersediaan tinggi (13,6%), sewa jangka panjang ≥30 malam (11,1%), rumah utuh ketersediaan rendah (31,7%), dan rumah utuh ketersediaan tinggi (13,1%).
- K-Prototypes k = 5 dipilih karena keempat fitur ikut membedakan segmen (eta² minimum menginap 0,665 vs 0,080 pada Gower–PAM k = 4), mengumpulkan 96,2% listing ≥30 malam dalam satu segmen (95,6% pada sampel 5.000), dan stabil (ARI rata-rata 0,980).
- Silhouette tidak dijadikan penentu karena setiap metode unggul di ruang jaraknya sendiri.

## Anggota Kelompok dan Kontribusi

| Nama | NRP | Kontribusi |
|---|---|---|
| Shafira Fajriyatul Hasanah | 5052241011  | **Notebook bagian tengah (5–6)**, pemodelan: Gower–PAM (matriks jarak Gower, pemilihan k, model terpilih) dan K-Prototypes (persiapan data dan nilai gamma, pemilihan k dan gamma, model terpilih) |
| Elena Miska Faradisa | 5052241022 | **Notebook bagian akhir (7–9)**, Mengerjakan analisis stabilitas, perbandingan dan sensitivitas Gower–PAM vs K-Prototypes, penetapan seluruh data ke cluster, rekomendasi model akhir beserta visualisasinya, serta kesimpulan (bagian 7.6 sampai 9), dan penyusunan isi Infografis |
| Najwa Aulia | 5052241035 | **Notebook bagian awal (0–4):** setup, load data, preprocessing (tipe data, missing value, duplikasi, nilai tidak valid, konsistensi kategori, pembersihan), EDA, persiapan data untuk clustering (transformasi log, definisi fitur, sampel terstratifikasi, standardisasi) dan penyusunan desain Infografis  |

## Sumber data dan cara mengakses

- **Dataset:** New York City Airbnb Open Data 2019, disusun oleh dgomonov di Kaggle dan bersumber dari [Inside Airbnb](http://insideairbnb.com/).
- **Tautan:** https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
- **File yang dipakai:** `AB_NYC_2019.csv` (48.895 baris, 16 kolom).
- File data **tidak disertakan** di repositori atau zip ini. Unduh sendiri dari tautan di atas (perlu login Kaggle).
- Kolom `host_name` berisi nama orang sehingga tidak dianalisis dan tidak dipublikasikan. File hasil notebook hanya memuat `id` listing, variabel penawaran, dan label cluster.

## Tautan

- Notebook: [Buka di Google Colab](https://colab.research.google.com/drive/11mgV8yNAHyq-36bNgXJY5ZBwaY00l7Va?usp=sharing)
- Infografis: [Infografis_USML_NYC_Airbnb.pdf](https://canva.link/jfpz7cqtprca8td) (berkas PDF juga ada di folder pengumpulan)


## Cara menjalankan analisis

**Google Colab (disarankan)**

1. Buka tautan notebook, lalu pilih **File → Save a copy in Drive**.
2. Unduh `AB_NYC_2019.csv` dari Kaggle, lalu unggah ke panel **Files** di Colab (folder yang sama dengan notebook).
3. Paket tambahan (`kmedoids`, `kmodes`) terpasang otomatis oleh sel `!pip install kmedoids kmodes` di awal bagian 5.
4. Pilih **Runtime → Run all**. Waktu jalan sekitar 6–8 menit karena ada uji stabilitas (pengulangan clustering pada banyak subsampel).

**Lokal**

```bash
pip install -r requirements.txt
jupyter notebook USML_Airbnb_Clustering.ipynb
```

Letakkan `AB_NYC_2019.csv` di folder yang sama dengan notebook. Semua proses acak memakai `SEED = 42` sehingga hasilnya dapat diulang. Notebook sudah diuji dijalankan dari awal sampai akhir tanpa galat.

**Dari GitHub**

Repositori: [Segmentasi-Listing-Airbnb-New-York-City-Kelompok-5-Final-Project-USML](https://github.com/elenafaradisa/Segmentasi-Listing-Airbnb-New-York-City-Kelompok-5-Final-Project-USML)

*Cara A: buka langsung di Colab tanpa instal apa pun*

1. Buka `USML_Airbnb_Clustering.ipynb` di halaman repositori GitHub.
2. Ganti `github.com` pada alamat browser menjadi `colab.research.google.com/github`, lalu tekan Enter. Contoh: `[https://colab.research.google.com/github/USERNAME/FP_USML_NYC_Airbnb/blob/main/USML_Airbnb_Clustering.ipynb](https://colab.research.google.com/github/elenafaradisa/Segmentasi-Listing-Airbnb-New-York-City-Kelompok-5-Final-Project-USML/blob/main/USML_Airbnb_Clustering.ipynb)`.
3. Unduh `AB_NYC_2019.csv` dari Kaggle, unggah ke panel **Files** di Colab, lalu pilih **Runtime → Run all**.

*Cara B: clone dan jalankan di komputer sendiri*

```bash
git clone https://github.com/elenafaradisa/Segmentasi-Listing-Airbnb-New-York-City-Kelompok-5-Final-Project-USML.git
cd Segmentasi-Listing-Airbnb-New-York-City-Kelompok-5-Final-Project-USML
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Unduh `AB_NYC_2019.csv` dari Kaggle dan letakkan di folder `FP_USML_NYC_Airbnb` (sejajar dengan notebook), lalu jalankan:

```bash
jupyter notebook USML_Airbnb_Clustering.ipynb
```

Di Jupyter pilih **Kernel → Restart & Run All**, atau buka di VS Code dengan ekstensi Jupyter lalu pilih **Run All**. Membutuhkan Python 3.10 atau lebih baru.

Dataset tidak diunggah ke repositori karena mengikuti lisensi Kaggle dan memuat kolom `host_name`. Semua proses acak memakai `SEED = 42` sehingga hasilnya dapat diulang.

## Alur notebook

| Bagian | Isi |
|---|---|
| 0. Setup | Import library, pengaturan tampilan grafik |
| 1. Load data | Membaca `AB_NYC_2019.csv` |
| 2. Preprocessing | Tipe data, missing value, duplikasi, nilai tidak valid, konsistensi kategori, seleksi kolom dan pembersihan |
| 3. EDA | Statistik deskriptif, distribusi dan outlier, distribusi kategori, perbandingan harga, korelasi |
| 4. Persiapan data | Transformasi log, definisi fitur clustering dan profiling, sampel terstratifikasi 5.000 listing, standardisasi z-score |
| 5. Gower–PAM | Matriks jarak Gower, pemilihan k |
| 6. K-Prototypes | Pemilihan k dan gamma |
| 7. Perbandingan | Silhouette di dua ruang jarak, profil cluster, ARI antarmetode, stabilitas, kontribusi fitur, sensitivitas, k = 5, penetapan ke seluruh data |
| 8.1– 8.2	| Ringkasan bukti, profil akhir, dan pilihan solusi |
| 8.3	| Grafik yang dipakai di infografis PDF (label S1–S5 = cluster C0–C4) |
| 8.4	| Angka pendukung infografis (temuan wilayah, ulasan, host, dan stabilitas) |
| 8.5	| Grafik ringkasan tambahan G1–G9 (versi ringkas seluruh bukti) |
| 8.6– 8.7	| Keterbatasan dan hal yang perlu diperiksa sebelum hasil digunakan |
| 9. Kesimpulan	| Jawaban pertanyaan analisis dan rekomendasi |

## File keluaran notebook

| File / folder | Isi |
|---|---|
| `sample_preprocessed.csv` | Sampel 5.000 listing setelah preprocessing |
| `sample_clustered.csv` | Sampel beserta label cluster dari setiap model |
| `label_cluster_seluruh_data.csv` | Label cluster untuk seluruh 48.884 listing |
| `segmen_final.csv` | Segmen akhir K-Prototypes k = 5 untuk setiap `id` |
| `grafik/` | Grafik ringkasan tambahan G1–G9 (bagian 8.5) |
| `infografis/` | Grafik yang dipakai di infografis PDF (bagian 8.3) |

## Isi folder pengumpulan

```
FP_USML_NYC_Airbnb/
├── README.md
├── USML_Airbnb_Clustering.ipynb
├── Infografis_USML_NYC_Airbnb.pdf
└── requirements.txt
```

## Deklarasi penggunaan AI

- **Alat AI:** ChatGPT dan Claude
- - **Tujuan:** membantu menyusun kode, mencari penyebab error, merapikan struktur notebook, merancang isi infografis, dan menyusun dokumentasi.
- **Bagian yang diabntu:**
- - **Claude:** menyusun rancangan isi infografis, menulis sel grafik bagian 8.3, dan memeriksa kesesuaian notebook, dan infografis dengan rubrik.
  - **ChatGPT:** membantu memahami alur kode preprocessing dan clustering, menjelaskan metode Gower-PAM dan K-Prototypes, serta menginterpretasikan hasil evaluasi dan segmentasi.
- **Verifikasi oleh tim:** menjalankan ulang seluruh notebook dari awal (Runtime → Run all) tanpa galat, dan angka di infografis dicocokkan dengan output tabel 8.1, 8.2, dan 8.4.
