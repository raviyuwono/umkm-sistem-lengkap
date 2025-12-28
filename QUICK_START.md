# 🚀 Quick Start Guide

## Cara Tercepat Memulai

### Option 1: Test Sistem Tanpa Training (Recommended untuk Demo Cepat)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Test fungsi dasar sistem
python test_system.py
```

Output akan menampilkan:
- ✅ Auto-load dataset CSV
- ✅ Preprocessing text (cleaning, normalization)
- ✅ Dataset splitting (train/val/test)

### Option 2: Run dengan Jupyter Notebook (Recommended untuk Eksplorasi)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Jupyter
jupyter notebook

# 3. Buka: notebooks/demo_complete_system.ipynb
# 4. Run all cells
```

Notebook akan:
- Load dataset otomatis
- Train model ABSA dengan IndoBERT
- Evaluasi performa
- Generate rekomendasi konten

### Option 3: Run Full API Server

```bash
# 1. Setup
./quick_start.sh

# 2. Start server
cd backend
python main.py

# 3. Akses API docs
# Buka browser: http://localhost:8000/docs
```

## 📤 Upload Dataset Baru

### Via API (setelah server running):

```bash
curl -X POST "http://localhost:8000/api/dataset/upload" \
  -F "file=@path/to/your/dataset.csv"
```

### Via Python:

```python
import requests

with open('your_dataset.csv', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/dataset/upload',
        files={'file': f}
    )
print(response.json())
```

## 🎯 Format Dataset CSV

File CSV harus memiliki kolom:
- `review`: Teks ulasan/komentar
- `food_quality`: positive/negative/neutral
- `service`: positive/negative/neutral
- `price`: positive/negative/neutral

Contoh:
```csv
review,food_quality,service,price
"Makanan enak banget",positive,neutral,neutral
"Pelayanan lambat tapi harga murah",neutral,negative,positive
```

## 🤖 Menggunakan Model untuk Prediksi

Setelah training selesai:

```python
import requests

# Prediksi sentiment
response = requests.post(
    'http://localhost:8000/api/sentiment/predict-single',
    json={
        'text': 'Makanannya enak, pelayanannya ramah!'
    }
)

result = response.json()
print(result['result']['predictions'])
```

## 📝 Generate Rekomendasi Konten

```python
# Generate caption, hashtags, dan waktu posting
response = requests.post(
    'http://localhost:8000/api/content/generate-complete',
    json={
        'sentiment_analysis': {
            'food_quality': ['positive', 0.95],
            'service': ['positive', 0.85],
            'price': ['neutral', 0.60]
        },
        'content_theme': 'product',
        'location': 'Malang'
    }
)

content = response.json()['content_package']
print("Captions:", content['captions'])
print("Hashtags:", content['hashtags'])
print("Posting Times:", content['posting_times'])
```

## 🐳 Run dengan Docker

```bash
# Build dan run
docker-compose up -d

# Check logs
docker-compose logs -f backend

# Stop
docker-compose down
```

## ❓ Troubleshooting

### Dataset tidak ditemukan?
Pastikan file CSV ada di `data/raw/dataset_absa_-_Sheet1.csv`

### Import error?
```bash
pip install -r requirements.txt
```

### CUDA out of memory?
Kurangi `batch_size` dalam config atau gunakan CPU

### Port 8000 sudah digunakan?
Ubah port di `backend/main.py`:
```python
uvicorn.run("main:app", port=8001)
```

## 📚 Dokumentasi Lengkap

- README.md - Overview sistem
- USAGE_GUIDE.md - Panduan lengkap
- notebooks/demo_complete_system.ipynb - Demo interaktif

## 🆘 Need Help?

Contact: ravi.athallah@example.com
