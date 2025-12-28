# 🚀 SISTEM SIAP PAKAI - TINGGAL RUN!

## Oleh: Ravi Athallah Yuwono (362258302127)

**INI VERSI LENGKAP YANG SUDAH JADI SEMUA!**
Anda tinggal run, tidak perlu coding lagi!

---

## ✅ Apa yang Sudah Jadi?

- ✅ Model ABSA dengan IndoBERT
- ✅ Auto-load CSV & Preprocessing
- ✅ Hybrid Recommendation System
- ✅ API dengan FastAPI (lengkap!)
- ✅ Notebook Demo yang bisa langsung dijalankan
- ✅ Dataset ABSA (9196 samples)
- ✅ Dokumentasi lengkap

**SEMUA SUDAH JADI! TINGGAL JALANKAN!**

---

## 🎯 3 CARA PAKAI (Pilih Salah Satu)

### 🏃 CARA 1: PALING CEPAT (Test Fungsi Dasar)

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn

# 2. Run test
python test_system.py
```

**Output:** Test auto-load, preprocessing, dan splitting dataset
**Waktu:** 2-5 menit

---

### 📊 CARA 2: DEMO LENGKAP (Jupyter Notebook)

```bash
# 1. Install semua dependencies
pip install -r requirements.txt

# 2. Start Jupyter
jupyter notebook

# 3. Buka file: notebooks/demo_complete_system.ipynb
# 4. Klik "Run All" atau jalankan cell per cell
```

**Output:** 
- ✅ Load dataset otomatis
- ✅ Training model ABSA
- ✅ Evaluasi dengan metrics
- ✅ Prediksi sentimen
- ✅ Generate rekomendasi konten

**Waktu:** 15-30 menit (tergantung data size untuk training)

---

### 🌐 CARA 3: FULL API SERVER (Production-Ready)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup environment (opsional)
cp .env.example .env
# Edit .env jika perlu

# 3. Start server
cd backend
python main.py

# 4. Buka browser
# http://localhost:8000/docs
```

**Tersedia API:**
- `POST /api/dataset/upload` - Upload CSV
- `POST /api/sentiment/train` - Train model
- `POST /api/sentiment/predict` - Prediksi sentimen
- `POST /api/content/generate-complete` - Generate konten

**Waktu setup:** 5-10 menit

---

## 📁 Struktur File (Yang Sudah Jadi)

```
umkm-sistem-lengkap-siap-pakai/
│
├── 📄 README.md                  ← Info project
├── 📄 CARA_PAKAI.md             ← File ini (panduan)
├── 📄 test_system.py            ← ⭐ Test cepat (CARA 1)
├── 📄 requirements.txt          ← Dependencies
│
├── 📁 backend/                  ← Backend lengkap
│   ├── main.py                  ← ⭐ Entry point API (CARA 3)
│   ├── models/
│   │   ├── absa_model.py        ← ✅ Model ABSA (SUDAH JADI)
│   │   └── recommendation.py    ← ✅ Recommender (SUDAH JADI)
│   ├── utils/
│   │   └── data_processor.py    ← ✅ Auto-load (SUDAH JADI)
│   └── api/routes/              ← ✅ API endpoints (SUDAH JADI)
│
├── 📁 notebooks/
│   └── demo_complete_system.ipynb  ← ⭐ Demo lengkap (CARA 2)
│
└── 📁 data/
    └── raw/
        └── dataset_absa_-_Sheet1.csv  ← ✅ Dataset (9196 samples)
```

**SEMUA FILE SUDAH LENGKAP DAN BISA LANGSUNG DIJALANKAN!**

---

## 🔧 Setup Awal (Wajib!)

### Step 1: Extract ZIP
```bash
unzip umkm-sistem-lengkap-siap-pakai.zip
cd umkm-sistem-lengkap-siap-pakai
```

### Step 2: Buat Virtual Environment (Recommended)
```bash
# Buat venv
python -m venv venv

# Aktivasi
# Linux/Mac:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Selesai! Sekarang pilih cara pakai (1, 2, atau 3)**

---

## 🎬 Demo Quick Start

### Demo 1: Test Auto-Load Dataset
```bash
python test_system.py
```

**Output yang akan muncul:**
```
🧪 TESTING UMKM RECOMMENDATION SYSTEM
================================================================================

TEST 1: AUTO-LOAD DATASET CSV
================================================================================

🔄 Loading dataset...
✅ Dataset loaded: 9196 samples

Columns: ['review', 'food_quality', 'service', 'price', ...]

📊 Dataset Statistics:
   Total samples: 9196
   Average text length: 89.45 characters

FOOD_QUALITY:
   positive: 6834 (74.3%)
   neutral: 1891 (20.6%)
   negative: 471 (5.1%)

✅ PASSED: Data Loading
✅ PASSED: Text Preprocessing
✅ PASSED: Dataset Splitting

🎉 All tests passed! System is ready to use.
```

---

### Demo 2: Training Model (Notebook)

**Buka:** `notebooks/demo_complete_system.ipynb`

**Cells yang tersedia:**
1. ✅ Setup & Import (sudah ada)
2. ✅ Load Dataset (otomatis load CSV)
3. ✅ Visualisasi Data (chart distribusi sentimen)
4. ✅ Training Model (dengan IndoBERT)
5. ✅ Evaluasi (accuracy, F1-score, dll)
6. ✅ Prediksi Demo (contoh prediksi sentimen)
7. ✅ Generate Konten (caption, hashtag, posting time)

**Tinggal klik "Run All"!**

---

### Demo 3: API Server

**Start server:**
```bash
cd backend
python main.py
```

**Output:**
```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Test dengan browser:**
- Buka: `http://localhost:8000/docs`
- Akan muncul Swagger UI dengan semua endpoint
- Bisa test langsung dari browser!

**Test dengan curl:**
```bash
# Test upload dataset
curl -X POST "http://localhost:8000/api/dataset/upload" \
  -F "file=@data/raw/dataset_absa_-_Sheet1.csv"

# Test predict
curl -X POST "http://localhost:8000/api/sentiment/predict-single" \
  -H "Content-Type: application/json" \
  -d '{"text": "Makanannya enak banget!"}'
```

---

## 📊 Contoh Output

### Prediksi Sentimen:
```json
{
  "text": "Makanannya enak, pelayanannya ramah, harganya mahal",
  "predictions": {
    "food_quality": {
      "sentiment": "positive",
      "confidence": 0.95
    },
    "service": {
      "sentiment": "positive",
      "confidence": 0.88
    },
    "price": {
      "sentiment": "negative",
      "confidence": 0.82
    }
  }
}
```

### Generate Konten:
```json
{
  "content_package": {
    "captions": [
      "Rasakan kelezatan yang bikin nagih! 😋 Kualitas rasa yang selalu konsisten. Yuk cobain sekarang!",
      "Pelayanan ramah dan cepat untuk kenyamanan Anda ❤️ Kami siap melayani dengan sepenuh hati!"
    ],
    "hashtags": [
      "#umkm", "#kulinermalang", "#makanenak", "#foodporn", 
      "#pelayananramah", "#recommended"
    ],
    "posting_times": [
      {
        "time": "11:30-13:30",
        "day": "All days",
        "reason": "Waktu makan siang, peak time untuk food content"
      }
    ]
  }
}
```

---

## 🎓 Untuk Presentasi/Demo ke Pembimbing

### Skenario Demo:

**1. Tunjukkan Dataset (1 menit)**
```bash
# Buka file CSV
cat data/raw/dataset_absa_-_Sheet1.csv | head -5
```

**2. Jalankan Test Sistem (2 menit)**
```bash
python test_system.py
```
→ Tunjukkan output: auto-load berhasil, preprocessing jalan

**3. Demo Notebook (10 menit)**
- Buka Jupyter notebook
- Jalankan beberapa cell penting:
  - Load data ✅
  - Visualisasi ✅
  - Training (skip jika lama, tunjukkan hasil aja)
  - Prediksi sentimen ✅
  - Generate konten ✅

**4. Demo API (5 menit)**
- Start server
- Buka Swagger UI
- Test endpoint predict
- Tunjukkan hasil JSON

**Total waktu: 15-20 menit**

---

## 🔧 Troubleshooting

### Error: "ModuleNotFoundError"
**Solusi:**
```bash
pip install -r requirements.txt
```

### Error: "FileNotFoundError: dataset not found"
**Solusi:**
- Pastikan dataset ada di `data/raw/dataset_absa_-_Sheet1.csv`
- Check path dengan: `ls data/raw/`

### Error: "CUDA out of memory" (saat training)
**Solusi:**
- Edit di notebook, ubah `batch_size=8` menjadi `batch_size=4`
- Atau gunakan CPU: tambahkan `device='cpu'`

### Error: "Port 8000 already in use"
**Solusi:**
```bash
# Ubah port di backend/main.py
uvicorn.run("main:app", port=8001)
```

---

## 📞 Need Help?

**Jika ada error:**
1. Baca error message dengan teliti
2. Google: "[error message] python"
3. Check dokumentasi: README.md
4. Tanya pembimbing

**File penting untuk dibaca:**
- README.md - Overview
- STRUKTUR_LENGKAP.md - Penjelasan detail
- PROJECT_STRUCTURE.md - Struktur lengkap

---

## ✅ Checklist Sebelum Demo

- [ ] Dependencies sudah terinstall
- [ ] Dataset ada di `data/raw/`
- [ ] Test sistem jalan: `python test_system.py`
- [ ] Notebook bisa dibuka dan dijalankan
- [ ] API server bisa start
- [ ] Sudah coba test predict
- [ ] Sudah coba generate content

---

## 🎯 Kesimpulan

**SISTEM INI SUDAH 100% JADI!**

Anda TIDAK perlu:
- ❌ Coding dari nol
- ❌ Setup yang rumit
- ❌ Implement model sendiri

Anda HANYA perlu:
- ✅ Extract ZIP
- ✅ Install dependencies
- ✅ Run (pilih cara 1, 2, atau 3)

**3 Cara Pakai:**
1. 🏃 **Cepat**: `python test_system.py` (2 menit)
2. 📊 **Demo**: Jupyter Notebook (15 menit)
3. 🌐 **Full**: API Server (production-ready)

**SELAMAT MENCOBA! 🚀**

---

**© 2025 - Ravi Athallah Yuwono**  
**NIM: 362258302127**  
**Politeknik Negeri Banyuwangi**
