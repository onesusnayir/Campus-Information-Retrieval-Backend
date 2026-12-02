# Campus Information Retrieval Backend

Backend REST API untuk sistem **Information Retrieval (IR)** dokumen arsip kampus (UPN "Veteran" Jakarta) berbasis **Flask**. Proyek ini mengimplementasikan dua model temu kembali informasi, yaitu **Boolean Retrieval** dan **Vector Space Model (VSM)** dengan pembobotan **TF-IDF** serta **Cosine Similarity**.

---
## Link Deployment Backend (Vercel)
API backend yang telah di hosting dapat diakses melalui link berikut:

[Link API Backend](https://campus-information-retrieval-backen.vercel.app/)

---
## Implementasi Frontend
Aplikasi web yang telah dikembangkan secara utuh, dengan mengintegrasikan antarmuka pengguna (frontend) dan logika backend, dapat diakses melalui tautan berikut:

[Link Web App](https://onesusnayir.github.io/Campus-Information-Retrieval/)

Sementara itu, kode sumber yang digunakan untuk membangun antarmuka pengguna (frontend) dapat diakses melalui repositori GitHub berikut:

[Link Github Frontend](https://github.com/onesusnayir/Campus-Information-Retrieval)

---

## Fitur Utama

- **Pra-pemrosesan Teks Bahasa Indonesia**:
  - Case folding (konversi ke huruf kecil)
  - Pembersihan karakter khusus/non-alfanumerik
  - Tokenisasi
  - Stopword removal menggunakan korpus `indonesian` dari **NLTK** (disimpan secara lokal di `nltk_data/`)
  - Stemming Bahasa Indonesia menggunakan **Sastrawi**
- **Boolean Retrieval**:
  - Mendukung operator logika dalam Bahasa Inggris maupun Bahasa Indonesia: `AND` / `DAN`, `OR` / `ATAU`, `NOT` / `BUKAN`
  - Mendukung pengelompokan ekspresi menggunakan tanda kurung `(` `)`
  - Prioritas operator: `NOT` > `AND` > `OR` (diproses dengan konversi Infix ke Postfix)
- **Vector Space Model (VSM)**:
  - Pembobotan query menggunakan skema $TF = 1 + \log_{10}(f)$ dan $IDF$ dari `inverted_index.json`
  - Perhitungan relevansi menggunakan **Cosine Similarity**
  - Pengurutan hasil dari skor tertinggi ke terendah, dengan tie-breaker berdasarkan tanggal dokumen terbaru ke terlama
  - Mendukung pembatasan jumlah hasil melalui parameter `topK`
- **CORS Enabled**: Siap diakses oleh aplikasi frontend melalui `flask-cors`.

---

## Struktur Proyek

```text
Projek_IR_Backend/
├── app.py                  # Aplikasi utama Flask, logika IR (Boolean & VSM), dan API routes
├── collection.json         # Koleksi 100 dokumen beserta metadata & konten
├── inverted_index.json     # Inverted index (df, idf, posting_list dengan tf & tfidf)
├── index_metadata.json     # Statistik indeks (total_documents, total_terms, average_document_length, document_lengths)
├── nltk_data/              # Data korpus stopwords NLTK lokal
├── requirements.txt        # Daftar dependensi Python
└── .gitignore              # Konfigurasi file yang diabaikan Git
```

---

## Prasyarat & Instalasi

> **Catatan:**
API telah di-hosting sehingga dapat diakses secara langsung melalui tautan berikut [Link API Backend](https://campus-information-retrieval-backen.vercel.app/). Pengguna dapat langsung mengakses API tanpa perlu mengikuti langkah-langkah instalasi dan konfigurasi di bawah ini.

Namun, jika pengguna ingin menjalankan aplikasi secara lokal, silakan mengikuti persyaratan dan langkah-langkah berikut.

Pastikan **Python 3** sudah terpasang di sistem Anda.

1. **Masuk ke direktori proyek**
   ```bash
   cd Projek_IR_Backend
   ```

2. **Buat dan aktifkan virtual environment**
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependensi**
   ```bash
   pip install -r requirements.txt
   ```

   > **Catatan:** Data stopwords NLTK sudah tersedia pada folder `nltk_data/` di dalam repositori, sehingga tidak perlu mengunduh ulang korpus stopwords secara terpisah.

---

## Menjalankan Server

Jalankan perintah berikut di dalam virtual environment yang aktif:

```bash
python app.py
```

Server akan berjalan secara default di:
- `http://localhost:5000` (atau `http://0.0.0.0:5000`) dengan mode `debug=True`.

---

## Dokumentasi API

### 1. Health Check
Memeriksa apakah API berjalan dengan baik.

- **Endpoint:** `GET /`
- **Contoh Response (`200 OK`):**
  ```json
  {
    "status": "success",
    "message": "Campus Information Retrieval API is running"
  }
  ```

---

### 2. Pencarian Boolean Retrieval
Mencari dokumen menggunakan ekspresi Boolean.

- **Endpoint:** `GET /api/search/boolean`
- **Query Parameters:**
  - `query` *(wajib)*: Kata kunci atau ekspresi Boolean (mendukung `AND`/`DAN`, `OR`/`ATAU`, `NOT`/`BUKAN`, dan tanda kurung `()`).
- **Contoh Request:**
  ```http
  GET /api/search/boolean?query=(penelitian DAN dosen) ATAU akreditasi
  ```
- **Contoh Response (`200 OK`):**
  ```json
  {
    "method": "Boolean Retrieval",
    "query": "(penelitian DAN dosen) ATAU akreditasi",
    "total": 5,
    "results": [
      {
        "doc_id": "D2",
        "nama_dokumen": "...",
        "link_dokumen": "...",
        "kategori_dokumen": "",
        "tanggal": "29 October 2021",
        "download_url": "...",
        "file_path": "...",
        "download_status": "success",
        "konten": "..."
      }
    ]
  }
  ```
- **Error Response (`400 Bad Request`):**
  - Jika `query` kosong atau format ekspresi Boolean tidak valid (misal kurung tidak berpasangan atau operator tanpa operand).

---

### 3. Pencarian Vector Space Model (VSM)
Mencari dan meranking dokumen berdasarkan kemiripan vektor (Cosine Similarity).

- **Endpoint:** `GET /api/search/vsm`
- **Query Parameters:**
  - `query` *(wajib)*: Kata kunci pencarian.
  - `topK` *(opsional, default: `10`, minimal: `1`)*: Jumlah maksimal dokumen teratas yang dikembalikan.
- **Contoh Request:**
  ```http
  GET /api/search/vsm?query=panduan agen perubahan&topK=5
  ```
- **Contoh Response (`200 OK`):**
  ```json
  {
    "method": "Vector Space Model",
    "query": "panduan agen perubahan",
    "total": 12,
    "results": [
      {
        "doc_id": "D1",
        "nama_dokumen": "Keputusan Menteri Nomor 164-P-2021, tentang Panduan Agen Perubahan Di Kemendikbu",
        "tanggal": "5 August 2021",
        "score": 0.874321,
        "konten": "..."
      }
    ]
  }
  ```
  > Field `total` menunjukkan total dokumen relevan yang ditemukan, sedangkan `results` dibatasi sebanyak `topK`.
- **Error Response (`400 Bad Request`):**
  - Jika `query` kosong atau `topK < 1`.

---

### 4. Daftar Seluruh Dokumen
Mengambil seluruh dokumen yang tersimpan di `collection.json`.

- **Endpoint:** `GET /api/documents`
- **Contoh Response (`200 OK`):**
  ```json
  {
    "total": 100,
    "results": [ ... ]
  }
  ```

---

## Ringkasan Dataset & Indeks

Berdasarkan `index_metadata.json`:
- **Total Dokumen:** `100` dokumen (`D1` – `D100`)
- **Total Term Unik:** `740` term
- **Rata-rata Panjang Dokumen:** `38.97` term

---

## Teknologi yang Digunakan

- [Python](https://www.python.org/)
- [Flask](https://flask.palletsprojects.com/) & [Flask-CORS](https://flask-cors.readthedocs.io/)
- [Sastrawi](https://github.com/har07/PySastrawi) (Indonesian Stemmer)
- [NLTK](https://www.nltk.org/) (Indonesian Stopwords)
