"""
Test Script Sederhana
Untuk test fungsi dasar sistem tanpa perlu training model lengkap
"""

import sys
sys.path.append('./backend')

from utils.data_processor import DataProcessor
from pathlib import Path

def test_data_loading():
    """Test loading dan preprocessing dataset"""
    print("=" * 80)
    print("TEST 1: AUTO-LOAD DATASET CSV")
    print("=" * 80)
    
    # Initialize processor
    processor = DataProcessor()
    
    # Load dataset
    dataset_path = "data/raw/dataset_absa_-_Sheet1.csv"
    
    if not Path(dataset_path).exists():
        print(f"❌ Dataset not found: {dataset_path}")
        return False
    
    print(f"\n🔄 Loading dataset from: {dataset_path}")
    df = processor.auto_load_csv(dataset_path)
    
    print(f"✅ Dataset loaded successfully!")
    print(f"   Total samples: {len(df)}")
    print(f"   Columns: {list(df.columns)}")
    
    # Get statistics
    stats = processor.get_statistics(df)
    print(f"\n📊 Dataset Statistics:")
    print(f"   Average text length: {stats['avg_text_length']:.2f} characters")
    
    print(f"\n📈 Sentiment Distribution:")
    for aspect, dist in stats['aspect_distribution'].items():
        print(f"\n   {aspect.upper()}:")
        for sentiment, count in dist.items():
            percentage = (count / stats['total_samples']) * 100
            print(f"      {sentiment}: {count} ({percentage:.1f}%)")
    
    return True

def test_preprocessing():
    """Test preprocessing functions"""
    print("\n" + "=" * 80)
    print("TEST 2: TEXT PREPROCESSING")
    print("=" * 80)
    
    processor = DataProcessor()
    
    # Test cases
    test_texts = [
        "Makanannya enak bgt!!! 😋😋😋 recommended banget deh",
        "Pelayanannya gak ramah, kasirnya judes",
        "Harga nya murah bgt cocok buat kantong mahasiswa",
        "Tempatnya cozy dan instagramable! #foodporn #kuliner",
        "@cafe_malang ini tempatnya kok gak bersih ya?? http://example.com"
    ]
    
    print("\n📝 Testing preprocessing on sample texts:\n")
    
    for i, text in enumerate(test_texts, 1):
        print(f"{i}. Original:")
        print(f"   {text}")
        
        cleaned = processor.clean_text(text)
        print(f"   After cleaning:")
        print(f"   {cleaned}")
        
        preprocessed = processor.preprocess_text(text)
        print(f"   After full preprocessing:")
        print(f"   {preprocessed}")
        
        # Detect code-mixing
        code_mix_score = processor.detect_code_mixing(text)
        print(f"   Code-mixing score: {code_mix_score:.2f}")
        print()
    
    return True

def test_data_splitting():
    """Test dataset splitting"""
    print("\n" + "=" * 80)
    print("TEST 3: DATASET SPLITTING")
    print("=" * 80)
    
    processor = DataProcessor()
    
    # Load dataset
    dataset_path = "data/raw/dataset_absa_-_Sheet1.csv"
    df = processor.auto_load_csv(dataset_path)
    
    print(f"\n🔄 Splitting dataset...")
    
    # Prepare dataset
    train_data, val_data, test_data = processor.prepare_dataset(
        df,
        apply_stemming=False,
        test_size=0.2,
        val_size=0.1
    )
    
    print(f"\n✅ Dataset split successfully!")
    print(f"   Train: {len(train_data['texts'])} samples")
    print(f"   Validation: {len(val_data['texts'])} samples")
    print(f"   Test: {len(test_data['texts'])} samples")
    
    print(f"\n📝 Sample preprocessed data:")
    print(f"\n   Original text:")
    print(f"   {train_data['raw_texts'][0]}")
    print(f"\n   Preprocessed text:")
    print(f"   {train_data['texts'][0]}")
    print(f"\n   Labels:")
    for aspect in ['food_quality', 'service', 'price']:
        label = train_data['labels'][aspect][0]
        sentiment = ['positive', 'neutral', 'negative'][label]
        print(f"      {aspect}: {sentiment}")
    
    return True

def main():
    """Run all tests"""
    print("\n🧪 TESTING UMKM RECOMMENDATION SYSTEM")
    print("=" * 80)
    print()
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Text Preprocessing", test_preprocessing),
        ("Dataset Splitting", test_data_splitting)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Error in {test_name}: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("  1. Run FastAPI server: python backend/main.py")
        print("  2. Or use Jupyter notebook: jupyter notebook notebooks/demo_complete_system.ipynb")
    else:
        print("\n⚠️ Some tests failed. Please check the errors above.")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
