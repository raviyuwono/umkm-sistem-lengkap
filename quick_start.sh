#!/bin/bash

# Quick Start Script untuk UMKM Recommendation System
# Author: Ravi Athallah Yuwono

echo "🚀 UMKM Recommendation System - Quick Start"
echo "==========================================="
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data/raw data/processed data/models logs

# Copy environment file if not exists
if [ ! -f ".env" ]; then
    echo "⚙️  Creating .env file..."
    cp .env.example .env
    echo "   Please edit .env file with your configuration"
fi

# Check if dataset exists
if [ -f "data/raw/dataset_absa_-_Sheet1.csv" ]; then
    echo "✓ Dataset found: data/raw/dataset_absa_-_Sheet1.csv"
else
    echo "⚠️  Dataset not found. Please place your CSV file in data/raw/"
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Edit .env file if needed"
echo "  2. Place your dataset in data/raw/ (if not done)"
echo "  3. Run: python backend/main.py"
echo "  4. Open browser: http://localhost:8000/docs"
echo ""
echo "Or run Jupyter notebook demo:"
echo "  jupyter notebook notebooks/demo_complete_system.ipynb"
echo ""
echo "Happy coding! 🎉"
