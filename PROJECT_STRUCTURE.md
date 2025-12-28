# 📁 Struktur Project

## Overview

Sistem Rekomendasi Konten Media Sosial UMKM - Tugas Akhir  
**Ravi Athallah Yuwono (362258302127)**

## 📂 Struktur Direktori Lengkap

```
umkm-recommendation-system/
│
├── 📄 README.md                      # Dokumentasi utama project
├── 📄 QUICK_START.md                 # Panduan quick start
├── 📄 USAGE_GUIDE.md                 # Panduan penggunaan lengkap
├── 📄 PROJECT_STRUCTURE.md           # File ini
├── 📄 requirements.txt               # Python dependencies
├── 📄 .env.example                   # Template environment variables
├── 📄 Dockerfile                     # Docker configuration
├── 📄 docker-compose.yml             # Docker Compose setup
├── 📄 quick_start.sh                 # Script setup otomatis
├── 📄 test_system.py                 # Script test fungsi dasar
│
├── 📁 backend/                       # Backend application
│   ├── 📄 __init__.py
│   ├── 📄 main.py                    # FastAPI entry point
│   │
│   ├── 📁 api/                       # API routes
│   │   ├── 📄 __init__.py
│   │   └── 📁 routes/
│   │       ├── 📄 __init__.py
│   │       ├── 📄 dataset.py         # Upload & manage datasets
│   │       ├── 📄 sentiment.py       # Sentiment analysis & training
│   │       ├── 📄 recommendation.py  # Recommendation system
│   │       └── 📄 content.py         # Content generation
│   │
│   ├── 📁 config/                    # Configuration
│   │   ├── 📄 __init__.py
│   │   └── 📄 settings.py            # Application settings
│   │
│   ├── 📁 models/                    # ML Models
│   │   ├── 📄 __init__.py
│   │   ├── 📄 absa_model.py          # ⭐ ABSA Model (IndoBERT/mBERT)
│   │   └── 📄 recommendation.py      # ⭐ Hybrid Recommender
│   │
│   ├── 📁 services/                  # Business logic services
│   │   └── 📄 __init__.py
│   │
│   └── 📁 utils/                     # Utility functions
│       ├── 📄 __init__.py
│       ├── 📄 data_processor.py      # ⭐ Auto-load CSV & preprocessing
│       └── 📄 logger.py              # Logging utility
│
├── 📁 data/                          # Data directory
│   ├── 📁 raw/                       # Raw datasets
│   │   └── 📄 dataset_absa_-_Sheet1.csv  # ⭐ Dataset ABSA
│   ├── 📁 processed/                 # Processed datasets (train/val/test)
│   └── 📁 models/                    # Saved models
│
├── 📁 notebooks/                     # Jupyter notebooks
│   └── 📄 demo_complete_system.ipynb # ⭐ Demo lengkap sistem
│
├── 📁 tests/                         # Test files
│   ├── 📁 unit/
│   └── 📁 integration/
│
└── 📁 frontend/                      # Frontend (future development)
    └── 📁 src/
```

## 🔑 File Penting

### 1. **Backend Core**

#### `backend/main.py`
- Entry point FastAPI application
- Route registration
- CORS configuration
- Startup/shutdown events

#### `backend/models/absa_model.py` ⭐
**Model ABSA dengan IndoBERT/mBERT**
- Class `ABSAModel`: PyTorch model dengan multi-task learning
- Class `ABSATrainer`: Training, evaluation, prediction
- Fine-tuning untuk 3 aspek: food_quality, service, price
- Support IndoBERT dan mBERT untuk code-mixing

**Key Features:**
```python
# Initialize
trainer = ABSATrainer(model_name='indobenchmark/indobert-base-p1')

# Train
history = trainer.train(train_texts, train_labels, ...)

# Predict
predictions = trainer.predict(texts)
# Returns: {'food_quality': [('positive', 0.95)], ...}
```

#### `backend/utils/data_processor.py` ⭐
**Auto-load CSV dan Preprocessing**
- Class `DataProcessor`: Load, clean, preprocess dataset
- Class `DataAugmenter`: Data augmentation
- Auto-detect format CSV
- Normalisasi slang Indonesia
- Code-mixing detection

**Key Features:**
```python
processor = DataProcessor()

# Auto-load CSV
df = processor.auto_load_csv('dataset.csv')

# Preprocess & split
train, val, test = processor.prepare_dataset(df)
```

#### `backend/models/recommendation.py` ⭐
**Hybrid Recommendation System**
- Class `HybridRecommender`: 
  - Content-Based Filtering (TF-IDF + BERT)
  - Collaborative Filtering (SVD)
  - Sentiment-Driven Filtering (ABSA)
- Class `ContentGenerator`: Generate captions, hashtags, posting times

**Key Features:**
```python
recommender = HybridRecommender()

# Get recommendations
recs = recommender.hybrid_recommend(
    query_text="...",
    user_id=123,
    sentiment_data=[...]
)
```

### 2. **API Routes**

#### `backend/api/routes/dataset.py`
- `POST /api/dataset/upload` - Upload CSV
- `GET /api/dataset/list` - List datasets
- `GET /api/dataset/statistics/{filename}` - Get stats
- `POST /api/dataset/preprocess/{filename}` - Preprocess
- `DELETE /api/dataset/delete/{filename}` - Delete

#### `backend/api/routes/sentiment.py`
- `POST /api/sentiment/train` - Train model
- `GET /api/sentiment/training-status` - Check status
- `POST /api/sentiment/predict` - Predict multiple
- `POST /api/sentiment/predict-single` - Predict single
- `POST /api/sentiment/evaluate` - Evaluate model
- `GET /api/sentiment/models` - List models

#### `backend/api/routes/content.py`
- `POST /api/content/generate-caption` - Generate captions
- `POST /api/content/generate-hashtags` - Generate hashtags
- `GET /api/content/posting-times` - Suggest times
- `POST /api/content/generate-complete` - Complete package

### 3. **Notebooks**

#### `notebooks/demo_complete_system.ipynb` ⭐
**Demo Lengkap Sistem**
- Auto-load dataset CSV
- Visualisasi distribusi sentimen
- Training ABSA model dengan IndoBERT
- Evaluasi dengan metrics lengkap
- Prediksi sentimen untuk teks baru
- Content generation (caption, hashtag, posting time)

**Sections:**
1. Setup & Import
2. Auto-Load Dataset
3. Data Preprocessing
4. Model Training (IndoBERT)
5. Evaluation
6. Prediction Demo
7. Content Generation
8. Summary

### 4. **Configuration**

#### `backend/config/settings.py`
Centralized configuration:
- Database settings (PostgreSQL, MongoDB, Redis)
- Model settings (IndoBERT, mBERT)
- Training hyperparameters
- Recommendation weights
- API configuration

### 5. **Data**

#### `data/raw/dataset_absa_-_Sheet1.csv` ⭐
Dataset ABSA dengan format:
- `review`: Teks ulasan
- `food_quality`: positive/neutral/negative
- `service`: positive/neutral/negative  
- `price`: positive/neutral/negative

Total: 9196 samples (F&B reviews)

### 6. **Documentation**

#### `README.md`
- Overview sistem
- Fitur utama
- Teknologi stack
- Instalasi
- Penggunaan

#### `QUICK_START.md`
- 3 cara cepat memulai
- Upload dataset baru
- Format CSV
- Contoh prediksi
- Troubleshooting

#### `USAGE_GUIDE.md`
- Panduan lengkap step-by-step
- API documentation
- Workflow lengkap
- Troubleshooting detail
- Metrics & evaluasi

### 7. **Scripts**

#### `test_system.py`
Script test cepat fungsi dasar:
- Test auto-load CSV
- Test preprocessing
- Test dataset splitting

#### `quick_start.sh`
Setup automation script:
- Create venv
- Install dependencies
- Create directories
- Copy .env

## 🎯 Flow Penggunaan

### 1. Setup Awal
```bash
./quick_start.sh
```

### 2. Upload Dataset
```bash
python test_system.py  # Test load dataset
# atau via API setelah server running
```

### 3. Training Model
```python
# Via notebook
jupyter notebook notebooks/demo_complete_system.ipynb

# atau via API
curl -X POST http://localhost:8000/api/sentiment/train
```

### 4. Prediksi & Rekomendasi
```python
# Predict sentiment
curl -X POST http://localhost:8000/api/sentiment/predict-single \
  -d '{"text": "Makanan enak!"}'

# Generate content
curl -X POST http://localhost:8000/api/content/generate-complete \
  -d '{"sentiment_analysis": {...}}'
```

## 🔧 Teknologi Stack

### Backend
- **Framework**: FastAPI
- **ML**: PyTorch, Transformers (Hugging Face)
- **NLP Models**: IndoBERT, mBERT
- **Database**: PostgreSQL, MongoDB, Redis
- **Processing**: Pandas, NumPy, Scikit-learn

### Model
- **ABSA**: IndoBERT (indobenchmark/indobert-base-p1)
- **Code-Mixing**: mBERT (bert-base-multilingual-cased)
- **Recommendation**: Hybrid (Content + Collaborative + Sentiment)

### Tools
- **API Docs**: Swagger/OpenAPI
- **Notebooks**: Jupyter
- **Deployment**: Docker, Docker Compose

## 📊 Key Features

### 1. Auto-Load Dataset
✅ Upload CSV via API  
✅ Validasi format otomatis  
✅ Preprocessing otomatis  
✅ Split train/val/test otomatis

### 2. ABSA Model
✅ IndoBERT untuk bahasa Indonesia  
✅ mBERT untuk code-mixing  
✅ Multi-task learning (3 aspek)  
✅ Transfer learning & fine-tuning

### 3. Hybrid Recommendation
✅ Content-based filtering  
✅ Collaborative filtering  
✅ Sentiment-driven filtering  
✅ Weighted combination

### 4. Content Generation
✅ Caption suggestions  
✅ Hashtag recommendations  
✅ Optimal posting times  
✅ Complete content package

## 🎓 Untuk Tugas Akhir

### Eksperimen yang Bisa Dilakukan
1. Perbandingan IndoBERT vs mBERT
2. Dengan/tanpa stemming
3. Dengan/tanpa data augmentation
4. Hyperparameter tuning
5. Evaluation metrics komprehensif
6. A/B testing simulation

### Metrics Evaluasi
- **ABSA**: Accuracy, Precision, Recall, F1-Score, Cohen's Kappa
- **Recommendation**: Precision@K, Recall@K, NDCG, MAP, MRR
- **Business**: Engagement Rate, ROI, Follower Growth

## 📞 Support

- **Author**: Ravi Athallah Yuwono
- **NIM**: 362258302127
- **Institution**: Politeknik Negeri Banyuwangi

---

**Last Updated**: December 2024
