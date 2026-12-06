# Dataset SPK Evaluasi Pola Konsumsi dan Menu Rendah Gula

## Cakupan dan status
Dataset ini merupakan paket prototipe penelitian. Seluruh 200 baris responden adalah **data sintetis**, bukan hasil survei dan tidak mewakili prevalensi masyarakat. Data pola konsumsi/asupan dibangkitkan secara simulatif untuk menguji pipeline, bukan untuk inferensi epidemiologis.

## Sumber dan batas interpretasi
1. **Permenkes RI No. 28 Tahun 2019**: acuan AKG. Tabel I Lampiran I memuat nilai menurut umur dan jenis kelamin; dataset membatasi subjek dewasa 19–64 tahun. Energi acuan dewasa yang digunakan: laki-laki 19–29=2650, 30–49=2550, 50–64=2150 kkal; perempuan 19–29=2250, 30–49=2150, 50–64=1800 kkal. Protein, karbohidrat, dan serat juga disimpan pada tabel acuan dalam kode pembangkit. Pengali aktivitas 0,90/1,00/1,12 adalah **asumsi operasional penelitian**, bukan angka pengali resmi Permenkes.
2. **Kemenkes GGL**: anjuran umum gula 50 g/orang/hari dipakai sebagai titik rujuk edukatif. Itu bukan target klinis individual dan tidak sama dengan ambang diagnosis.
3. **WHO, Guideline: Sugars intake for adults and children (2015)**: membahas *free sugars* (gula bebas) dan rekomendasi pengurangan di bawah 10% energi, dengan saran kondisional di bawah 5%. Nilai ini berbeda konsep dari total gula.
4. **Komposisi bahan**: nilai per 100 g pada `data_bahan_makanan.csv` berasal dari rekaman generik USDA FoodData Central SR Legacy yang diringkas untuk prototipe, bukan transkripsi resmi TKPI. TKPI Kemenkes 2020 yang diunggah digunakan sebagai rujukan lokal; TKPI menjelaskan bahwa beberapa nilai dapat berupa hasil imputasi atau *borrowed values*. Untuk skripsi final, cocokkan satu per satu bahan, kondisi mentah/matang, BDD dan zat gizi terhadap TKPI/rekaman FDC primer.

## File dan relasi
- `data_individu.csv`: 200 profil dewasa sintetis; `id_individu` adalah primary key.
- `data_aktivitas_fisik.csv`: satu baris per individu; FK `id_individu`.
- `data_pola_konsumsi.csv`: frekuensi kebiasaan dan estimasi gula harian sintetis; FK `id_individu`.
- `data_asupan_gizi.csv`: asupan harian sintetis; FK `id_individu`. `persentase_kecukupan_energi` dihitung dari energi harian / estimasi kebutuhan energi aktivitas × 100.
- `data_bahan_makanan.csv`: 50 bahan; komposisi per 100 g bagian yang dapat dimakan/keadaan pangan yang disebut pada nama.
- `data_kombinasi_menu.csv`: 50 resep/alternatif. Komposisi menggunakan ID bahan dan gram; seluruh total zat gizi dihitung sebagai Σ(nilai per 100 g × gram/100).
- `data_rule_fuzzy.csv`: 27 kombinasi aturan untuk tiga input (gula, kecukupan energi, kualitas menu). `nilai_output` merupakan konsekuen singleton untuk memetakan rule/ranking sederhana; untuk Mamdani penuh, definisikan fungsi keanggotaan output dan lakukan clipping MIN, agregasi MAX, lalu centroid.
- `data_membership_fuzzy.csv`: parameter rancangan membership functions. Parameter adalah usulan penelitian, bukan standar Kemenkes/WHO.

## Definisi gula
- `gula_g_per_100g` dan `total_gula_g` adalah **total sugars** menurut rekaman komposisi bahan yang digunakan.
- `gula_harian_g` / `konsumsi_gula_harian_g` pada responden sintetis adalah estimasi simulatif total gula harian; tidak dapat dipisahkan menjadi gula alami, gula tambahan, dan gula bebas karena tidak ada data resep/label rinci pada responden.
- `gula tambahan` adalah gula yang ditambahkan saat pengolahan/penyajian; `gula bebas` menurut WHO mencakup gula yang ditambahkan serta gula dalam madu, sirup, jus buah dan konsentrat jus. Total gula tidak boleh otomatis dianggap sama dengan gula bebas.
- Bahan tanpa gula tercatat 0 hanya bila rekaman komposisi menyatakan nol; bukan pengganti data yang hilang.

## Contoh hitung menu
Contoh `Nasi merah ayam brokoli`: nasi merah matang 150 g + dada ayam matang 100 g + brokoli kukus 100 g + tomat 50 g. Energi = 111×1,5 + 165×1 + 35×1 + 18×0,5 = 375,5 kkal. Gula total = 0,4×1,5 + 0 + 1,7 + 2,6×0,5 = 3,6 g. Perhitungan zat gizi lain mengikuti rumus yang sama. Angka pada CSV dihitung otomatis dan dapat berbeda pembulatan.

## Alur Fuzzy Mamdani yang disarankan
1. Pilih individu; ambil AKG berdasarkan umur dan jenis kelamin, lalu sesuaikan estimasi kebutuhan energi sesuai aktivitas (di sini faktor aktivitas hanya asumsi simulasi).
2. Bentuk input untuk setiap alternatif menu: gula total menu/porsi, kecukupan energi menu terhadap alokasi energi makan yang ditetapkan, dan skor kualitas menu. Hindari membandingkan energi satu menu dengan AKG harian penuh; tentukan alokasi per waktu makan.
3. Fuzzifikasi input dengan fungsi segitiga/trapesium di `data_membership_fuzzy.csv`. Kategori gula pada data responden adalah kategori simulatif, bukan diagnosis.
4. Evaluasi aturan IF-THEN: operator AND=MIN, agregasi=MAX. Defuzzifikasi output dengan centroid. `nilai_output` dalam CSV rules berguna sebagai titik konsekuen awal untuk prototipe ranking; jika implementasi Mamdani standar, gunakan himpunan output kontinu yang tertera pada membership file.
5. Urutkan skor centroid tertinggi, lalu terapkan pemeriksaan batasan gizi/porsi. Jangan rekomendasikan menu yang tidak sesuai alergi, kondisi medis, atau kebutuhan khusus.

## Contoh evaluasi/ranking (ilustratif)
Misalkan setelah fuzzifikasi suatu menu memiliki μ gula rendah=0,8; μ energi sesuai=0,7; μ kualitas tinggi=0,9. Aturan AND untuk kombinasi itu aktif sebesar MIN(0,8;0,7;0,9)=0,7. Aturan terkait lain dipotong pada α masing-masing, digabung MAX, lalu centroid menghasilkan skor crisp. Menu dengan centroid lebih tinggi dapat ditempatkan lebih atas **dalam konteks preferensi dan alokasi makan yang ditetapkan**. Skor tidak menyatakan pencegahan atau diagnosis diabetes.

## Peringatan metodologis
- Jangan memakai data sintetis untuk mengklaim hubungan konsumsi dan risiko diabetes pada populasi nyata.
- Dataset ini tidak berisi gula tambahan/gula bebas responden secara terpisah; kumpulkan melalui recall/FFQ/label produk jika variabel itu menjadi fokus.
- Total gula dari bahan tidak identik dengan gula bebas. Buah utuh dan susu tawar mengandung gula alami.
- Skor kualitas menu adalah heuristik awal, bukan skor gizi tervalidasi. Validasi komposisi, ukuran porsi, resep, dan aturan dengan ahli gizi.
- Sistem merupakan alat bantu edukasi/perencanaan menu, bukan alat diagnosis atau intervensi klinis diabetes.

## Referensi
- Kementerian Kesehatan RI. 2019. Permenkes No. 28 Tahun 2019 tentang Angka Kecukupan Gizi yang Dianjurkan untuk Masyarakat Indonesia.
- Kementerian Kesehatan RI. 2020. Tabel Komposisi Pangan Indonesia.
- World Health Organization. 2015. Guideline: Sugars intake for adults and children.
- USDA Agricultural Research Service. FoodData Central, SR Legacy (generic foods). https://fdc.nal.usda.gov/


## Pengembangan `data_kombinasi_menu.csv`

Dua kolom tambahan telah ditambahkan tanpa mengubah komposisi atau nilai gizi yang sudah ada:

- `bahan_yang_digunakan`: daftar nama bahan yang diekstrak dari `komposisi_bahan`, agar aplikasi lebih mudah menyaring menu berdasarkan bahan yang tidak disukai/alergi atau preferensi pengguna.
- `status_menu`: status katalog menu (`aktif` pada data awal). Kolom ini menunjukkan apakah menu tersedia untuk direkomendasikan, **bukan** apakah pengguna menyukai menu tersebut.

Status suka/tidak suka harus disimpan terpisah per pengguna dan per menu (misalnya dalam tabel riwayat preferensi dengan `id_individu`, `id_menu`, `status_preferensi`, dan `alasan_penolakan`). Ketika pengguna menolak menu, aplikasi menyaring menu itu dari hasil berikutnya untuk pengguna tersebut, lalu menampilkan alternatif dengan skor Fuzzy Mamdani tertinggi berikutnya. Jangan mengubah status katalog global menjadi “tidak disukai” hanya karena satu pengguna menolak menu.

Skor kelayakan tetap perlu dihitung ulang oleh aplikasi berdasarkan profil dan kebutuhan gizi pengguna. `skor_kualitas_menu` adalah atribut kualitas menu pada katalog, bukan skor kelayakan personal final.
