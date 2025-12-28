# Sistem Rekomendasi Konten Media Sosial UMKM
## Berdasarkan Analisis Sentimen Menggunakan Natural Language Processing

### Deskripsi Proyek
Sistem ini menggunakan **Aspect-Based Sentiment Analysis (ABSA)** dengan model **IndoBERT** dan **mBERT** untuk menganalisis sentimen komentar media sosial UMKM (khususnya kategori Food & Beverage), kemudian memberikan rekomendasi konten yang optimal.

### Fitur Utama
1. **Auto-Load Dataset**: Upload CSV baru akan otomatis ter-load dan diproses
2. **ABSA Model**: Analisis sentimen berbasis aspek (food_quality, service, price)
3. **IndoBERT & mBERT**: Fine-tuning untuk bahasa Indonesia dan code-mixing
4. **Hybrid Recommendation System**: Content-based + Collaborative + Sentiment-driven
5. **Generative Content Module**: Rekomendasi tema, caption, hashtag, waktu posting

### Teknologi Stack
- **Backend**: Python, FastAPI
- **ML Framework**: PyTorch, Transformers (Hugging Face)
- **NLP Models**: IndoBERT, mBERT
- **Database**: PostgreSQL, MongoDB, Redis
- **Frontend**: React.js, Tailwind CSS
- **Deployment**: Docker, Kubernetes

### Struktur Proyek
```
umkm-recommendation-system/
├── backend/
│   ├── api/                    # FastAPI endpoints
│   ├── models/                 # ML models (BERT, Recommendation)
│   ├── services/               # Business logic
│   ├── utils/                  # Utility functions
│   └── config/                 # Configuration files
├── data/
│   ├── raw/                    # Raw datasets
│   ├── processed/              # Processed datasets
│   └── models/                 # Saved models
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── frontend/
│   ├── src/
│   │   ├── components/         # React components
│   │   ├── pages/              # Page components
│   │   └── services/           # API services
│   └── public/
├── tests/
│   ├── unit/
│   └── integration/
└── docker/
    ├── Dockerfile.backend
    └── docker-compose.yml
```

### Instalasi
```bash
# Clone repository
git clone [repository-url]
cd umkm-recommendation-system

# Setup virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run backend
cd backend
uvicorn main:app --reload

# Run frontend (terminal baru)
cd frontend
npm install
npm start
```

### Dataset Format
CSV harus memiliki kolom:
- `review`: Teks ulasan/komentar
- `food_quality`: Label sentimen (positive/negative/neutral)
- `service`: Label sentimen (positive/negative/neutral)
- `price`: Label sentimen (positive/negative/neutral)

### Penggunaan
1. Upload dataset CSV melalui dashboard
2. Sistem otomatis melakukan preprocessing dan training
3. Model ABSA akan mengklasifikasi sentimen per aspek
4. Sistem memberikan rekomendasi konten berdasarkan analisis

### Model Training
```python
# Contoh training model
from models.absa_model import ABSAModel

model = ABSAModel(model_name='indobert-base-uncased')
model.train(train_data, val_data, epochs=5)
model.save('models/absa_indobert.pt')
```

### API Endpoints
- `POST /api/upload-dataset`: Upload CSV dataset
- `POST /api/train-model`: Train ABSA model
- `POST /api/analyze-sentiment`: Analyze sentiment
- `GET /api/recommendations`: Get content recommendations
- `POST /api/generate-content`: Generate content suggestions

### Metrik Evaluasi
- **ABSA Model**: Accuracy, Precision, Recall, F1-Score, Cohen's Kappa
- **Recommendation System**: Precision@K, Recall@K, NDCG, MAP, MRR
- **Business Impact**: Engagement Rate, ROI, Follower Growth

### Kontributor
- **Ravi Athallah Yuwono** (362258302127)
- **Pembimbing 1**: Sepyan Purnama Kristanto, S.Kom., M.Kom.
- **Pembimbing 2**: Arum Andary Ratri, S.Si., M.Si.

### Institusi
Program Studi Sarjana Terapan Teknologi Rekayasa Perangkat Lunak  
Jurusan Bisnis dan Informatika  
Politeknik Negeri Banyuwangi  
2025

### Lisensi
MIT License
