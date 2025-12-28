# Panduan Penggunaan Sistem Rekomendasi Konten UMKM

## 📋 Daftar Isi
1. [Instalasi](#instalasi)
2. [Setup Database](#setup-database)
3. [Running Backend](#running-backend)
4. [Upload dan Training Model](#upload-dan-training-model)
5. [Menggunakan API](#menggunakan-api)
6. [Demo dengan Jupyter Notebook](#demo-dengan-jupyter-notebook)

---

## 🚀 Instalasi

### Prerequisites
- Python 3.8 atau lebih tinggi
- pip (Python package manager)
- GPU (opsional, untuk training lebih cepat)

### Step 1: Clone Repository
```bash
git clone [repository-url]
cd umkm-recommendation-system
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv

# Aktivasi (Linux/Mac)
source venv/bin/activate

# Aktivasi (Windows)
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Setup Environment Variables
```bash
cp .env.example .env
# Edit .env sesuai konfigurasi Anda
```

---

## 🗄️ Setup Database

### PostgreSQL (Optional)
```bash
# Install PostgreSQL
# Buat database
createdb umkm_recommendation
```

### MongoDB (Optional)
```bash
# Install MongoDB
# Start MongoDB service
mongod --dbpath /path/to/data
```

### Redis (Optional)
```bash
# Install Redis
# Start Redis service
redis-server
```

**Note**: Untuk demo sederhana, database tidak wajib. Sistem dapat bekerja dengan file-based storage.

---

## 🎯 Running Backend

### Start FastAPI Server
```bash
cd backend
python main.py
```

Server akan berjalan di `http://localhost:8000`

### Akses API Documentation
Buka browser: `http://localhost:8000/docs`

---

## 📤 Upload dan Training Model

### Method 1: Menggunakan API

#### 1. Upload Dataset CSV
```bash
curl -X POST "http://localhost:8000/api/dataset/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/dataset.csv"
```

Response:
```json
{
  "status": "success",
  "message": "Dataset uploaded and processed successfully",
  "statistics": {...},
  "dataset_split": {
    "train": 7356,
    "validation": 919,
    "test": 1839
  }
}
```

#### 2. Train Model
```bash
curl -X POST "http://localhost:8000/api/sentiment/train" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "indobenchmark/indobert-base-p1",
    "num_epochs": 5,
    "learning_rate": 0.00002,
    "batch_size": 16
  }'
```

#### 3. Check Training Status
```bash
curl -X GET "http://localhost:8000/api/sentiment/training-status"
```

### Method 2: Menggunakan Jupyter Notebook

Buka `notebooks/demo_complete_system.ipynb` dan jalankan semua cells.

---

## 🔮 Menggunakan API

### 1. Predict Sentiment untuk Teks Tunggal
```bash
curl -X POST "http://localhost:8000/api/sentiment/predict-single" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Makanannya enak banget, pelayanannya ramah, tapi harganya agak mahal"
  }'
```

Response:
```json
{
  "status": "success",
  "result": {
    "text": "Makanannya enak banget...",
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
        "confidence": 0.75
      }
    }
  }
}
```

### 2. Generate Caption Suggestions
```bash
curl -X POST "http://localhost:8000/api/content/generate-caption" \
  -H "Content-Type: application/json" \
  -d '{
    "sentiment_analysis": {
      "food_quality": ["positive", 0.95],
      "service": ["positive", 0.85],
      "price": ["neutral", 0.60]
    },
    "content_theme": "product"
  }'
```

### 3. Generate Hashtags
```bash
curl -X POST "http://localhost:8000/api/content/generate-hashtags" \
  -H "Content-Type: application/json" \
  -d '{
    "sentiment_analysis": {
      "food_quality": ["positive", 0.95],
      "service": ["positive", 0.85],
      "price": ["neutral", 0.60]
    },
    "location": "Malang"
  }'
```

### 4. Get Posting Time Suggestions
```bash
curl -X GET "http://localhost:8000/api/content/posting-times"
```

### 5. Generate Complete Content Package
```bash
curl -X POST "http://localhost:8000/api/content/generate-complete" \
  -H "Content-Type: application/json" \
  -d '{
    "sentiment_analysis": {
      "food_quality": ["positive", 0.95],
      "service": ["positive", 0.85],
      "price": ["neutral", 0.60]
    },
    "content_theme": "product",
    "location": "Malang"
  }'
```

---

## 📓 Demo dengan Jupyter Notebook

### 1. Start Jupyter
```bash
cd notebooks
jupyter notebook
```

### 2. Buka Notebook
Pilih `demo_complete_system.ipynb`

### 3. Run All Cells
Notebook akan:
- Auto-load dataset CSV Anda
- Preprocessing otomatis
- Training model ABSA dengan IndoBERT
- Evaluasi model
- Generate rekomendasi konten

---

## 🎨 Workflow Lengkap

### Scenario: Upload Dataset Baru

1. **Siapkan file CSV** dengan format:
   ```csv
   review,food_quality,service,price
   "Makanan enak",positive,neutral,neutral
   "Pelayanan lambat",neutral,negative,neutral
   ```

2. **Upload via API atau Web Interface**
   ```python
   import requests
   
   with open('dataset.csv', 'rb') as f:
       files = {'file': f}
       response = requests.post(
           'http://localhost:8000/api/dataset/upload',
           files=files
       )
   print(response.json())
   ```

3. **Sistem Otomatis:**
   - ✅ Validasi struktur CSV
   - ✅ Preprocessing (cleaning, normalisasi slang)
   - ✅ Split train/val/test
   - ✅ Save processed data

4. **Train Model:**
   ```python
   response = requests.post(
       'http://localhost:8000/api/sentiment/train',
       json={
           'model_name': 'indobenchmark/indobert-base-p1',
           'num_epochs': 5
       }
   )
   ```

5. **Monitor Training:**
   ```python
   while True:
       status = requests.get(
           'http://localhost:8000/api/sentiment/training-status'
       ).json()
       
       if not status['training_status']['is_training']:
           break
       
       print(f"Progress: {status['training_status']['message']}")
       time.sleep(5)
   ```

6. **Gunakan Model untuk Prediksi:**
   ```python
   text = "Makanan enak, pelayanan ramah"
   response = requests.post(
       'http://localhost:8000/api/sentiment/predict-single',
       json={'text': text}
   )
   predictions = response.json()['result']['predictions']
   ```

7. **Generate Rekomendasi Konten:**
   ```python
   response = requests.post(
       'http://localhost:8000/api/content/generate-complete',
       json={
           'sentiment_analysis': predictions,
           'content_theme': 'product',
           'location': 'Malang'
       }
   )
   content_package = response.json()['content_package']
   ```

---

## 🔧 Troubleshooting

### Error: "Model not found"
**Solution**: Train model terlebih dahulu dengan `/api/sentiment/train`

### Error: "No processed data found"
**Solution**: Upload dan preprocess dataset dengan `/api/dataset/upload`

### Error: "CUDA out of memory"
**Solution**: 
- Kurangi `batch_size` dalam training config
- Atau gunakan CPU dengan menset `device='cpu'`

### Model accuracy rendah
**Solution**:
- Gunakan dataset yang lebih besar
- Tingkatkan `num_epochs`
- Aktifkan data augmentation dengan `use_augmentation=True`

---

## 📊 Metrics dan Evaluasi

### Metrics ABSA Model
- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall**: True positive rate
- **F1-Score**: Harmonic mean of precision & recall
- **Cohen's Kappa**: Agreement measure

### Target Performance
- Accuracy: ≥ 85%
- F1-Score: ≥ 0.83
- Cohen's Kappa: ≥ 0.70

---

## 🎓 Untuk Tugas Akhir

### Eksperimen yang Bisa Dilakukan

1. **Perbandingan Model:**
   - IndoBERT vs mBERT
   - Dengan/tanpa stemming
   - Dengan/tanpa data augmentation

2. **Hyperparameter Tuning:**
   - Learning rate: 1e-5, 2e-5, 5e-5
   - Batch size: 8, 16, 32
   - Epochs: 3, 5, 10

3. **Evaluasi Recommendation System:**
   - Precision@K, Recall@K
   - NDCG, MAP, MRR

4. **A/B Testing:**
   - Control vs Treatment group
   - Engagement rate improvement

---

## 📞 Support

Untuk pertanyaan atau issues:
- Email: ravi.athallah@example.com
- GitHub Issues: [repository-url]/issues

---

## 📄 License

MIT License - Free to use for academic and commercial purposes.

---

**Selamat menggunakan sistem! 🚀**
