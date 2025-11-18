from flask import Flask, render_template, request, jsonify
import pickle
import re
import os

app = Flask(__name__)

# Load the fake news classifier model and vectorizer
try:
    with open('fake_news_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    print("✓ Fake news classifier model loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Model files not found!")
    print("Please run 'python train_fake_news_model.py' first to create the model files.")
    model = None
    vectorizer = None

# ============== ROUTES ==============

@app.route('/')
def home():
    """Homepage - Landing page with information"""
    return render_template('home.html')

@app.route('/classify-page')
def classify_page():
    """Classification page"""
    if model is None:
        return "Model not loaded. Please train the model first by running 'python train_fake_news_model.py'", 500
    return render_template('classify.html')

# ============== API ENDPOINTS ==============

def preprocess_text(text):
    """Preprocess text for classification"""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

@app.route('/api/classify', methods=['POST'])
def classify():
    """API endpoint for fake news classification"""
    try:
        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
            
        # Get JSON data from request
        data = request.get_json()
        
        # Extract text
        news_text = data.get('text', '')
        
        if not news_text or len(news_text.strip()) < 10:
            return jsonify({'error': 'Please provide a valid news article (at least 10 characters).'}), 400
        
        # Preprocess text
        processed_text = preprocess_text(news_text)
        
        # Transform text using TF-IDF vectorizer
        text_tfidf = vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = model.predict(text_tfidf)[0]
        
        # Get decision function score (confidence)
        decision_score = model.decision_function(text_tfidf)[0]
        
        # Convert to probability-like score (0-100)
        # Positive score = fake, negative = real
        confidence = abs(decision_score) * 10
        confidence = min(confidence, 100)  # Cap at 100%
        
        # Determine classification
        if prediction == 1:
            classification = "Fake News"
            confidence_label = "Likely Fake"
        else:
            classification = "Real News"
            confidence_label = "Likely Real"
        
        # Analyze text characteristics
        word_count = len(news_text.split())
        char_count = len(news_text)
        has_excessive_caps = sum(1 for c in news_text if c.isupper()) > len(news_text) * 0.3
        has_excessive_punctuation = news_text.count('!') > 3 or news_text.count('?') > 3
        
        # Red flags
        red_flags = []
        if has_excessive_caps:
            red_flags.append("Excessive use of CAPITAL LETTERS")
        if has_excessive_punctuation:
            red_flags.append("Excessive exclamation marks or question marks")
        if word_count < 20:
            red_flags.append("Very short article (less credible)")
        
        # Keywords that suggest fake news
        fake_keywords = ['shocking', 'unbelievable', 'urgent', 'breaking', 'exposed', 'revealed', 'scandal']
        found_keywords = [kw for kw in fake_keywords if kw in news_text.lower()]
        if found_keywords:
            red_flags.append(f"Sensational keywords: {', '.join(found_keywords)}")
        
        # Prepare response
        result = {
            'prediction': int(prediction),
            'classification': classification,
            'confidence': float(confidence),
            'confidence_label': confidence_label,
            'word_count': word_count,
            'char_count': char_count,
            'red_flags': red_flags,
            'analysis': {
                'has_excessive_caps': has_excessive_caps,
                'has_excessive_punctuation': has_excessive_punctuation,
                'sensational_keywords': found_keywords
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Classification error: {str(e)}'}), 500

@app.route('/api/batch-classify', methods=['POST'])
def batch_classify():
    """API endpoint for batch classification of multiple articles"""
    try:
        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
            
        data = request.get_json()
        articles = data.get('articles', [])
        
        if not articles or not isinstance(articles, list):
            return jsonify({'error': 'Please provide a list of articles.'}), 400
        
        results = []
        
        for idx, article in enumerate(articles):
            if not article or len(article.strip()) < 10:
                continue
                
            processed_text = preprocess_text(article)
            text_tfidf = vectorizer.transform([processed_text])
            prediction = model.predict(text_tfidf)[0]
            decision_score = model.decision_function(text_tfidf)[0]
            confidence = min(abs(decision_score) * 10, 100)
            
            results.append({
                'index': idx,
                'text_preview': article[:100] + '...' if len(article) > 100 else article,
                'prediction': int(prediction),
                'classification': "Fake News" if prediction == 1 else "Real News",
                'confidence': float(confidence)
            })
        
        return jsonify({
            'total_articles': len(articles),
            'processed': len(results),
            'results': results,
            'summary': {
                'fake_count': sum(1 for r in results if r['prediction'] == 1),
                'real_count': sum(1 for r in results if r['prediction'] == 0)
            }
        })
    
    except Exception as e:
        return jsonify({'error': f'Batch classification error: {str(e)}'}), 500

# ============== ERROR HANDLERS ==============

@app.errorhandler(404)
def not_found(e):
    return "<h1>404 - Page Not Found</h1><p>The page you're looking for doesn't exist.</p>", 404

@app.errorhandler(500)
def server_error(e):
    return "<h1>500 - Server Error</h1><p>Something went wrong on the server.</p>", 500

# ============== MAIN ==============

if __name__ == '__main__':
    print("\n" + "="*50)
    print("📰 FAKE NEWS CLASSIFIER SYSTEM")
    print("="*50)
    
    if model is not None:
        print("✓ Flask server starting...")
        print("✓ Open your browser and go to: http://127.0.0.1:5000/")
        print("="*50 + "\n")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Cannot start server - model files missing!")
        print("\nPlease run this command first:")
        print("   python train_fake_news_model.py")
        print("="*50 + "\n")