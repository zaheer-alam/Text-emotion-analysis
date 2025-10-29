"""
Flask API for Text Emotion Analysis
Run this file to start the API server
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys

# Import your TextEmotionAnalyzer class
# Make sure text_emotion_analyzer.py is in the same directory
# from text_emotion_analyzer import TextEmotionAnalyzer

# For standalone testing, include the class here
from transformers import pipeline

class TextEmotionAnalyzer:
    def __init__(self):
        print("Loading emotion detection model...")
        self.classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )
        print("Model loaded successfully!")
        
        self.emotion_to_mood = {
            'joy': 'happy',
            'sadness': 'sad',
            'anger': 'aggressive',
            'fear': 'calm',
            'surprise': 'energetic',
            'disgust': 'aggressive',
            'neutral': 'calm'
        }
    
    def analyze_text(self, text):
        if not text or len(text.strip()) == 0:
            return {
                'error': 'Empty text provided',
                'dominant_emotion': 'neutral',
                'confidence': 0.0,
                'music_mood': 'calm'
            }
        
        results = self.classifier(text)[0]
        results_sorted = sorted(results, key=lambda x: x['score'], reverse=True)
        
        dominant = results_sorted[0]
        dominant_emotion = dominant['label']
        confidence = dominant['score']
        music_mood = self.emotion_to_mood.get(dominant_emotion, 'calm')
        all_emotions = {item['label']: round(item['score'], 3) for item in results}
        
        return {
            'dominant_emotion': dominant_emotion,
            'confidence': round(confidence, 3),
            'music_mood': music_mood,
            'all_emotions': all_emotions,
            'text_analyzed': text[:100] + '...' if len(text) > 100 else text
        }


# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Initialize analyzer (this will load the model once when server starts)
print("Initializing Text Emotion Analyzer...")
analyzer = TextEmotionAnalyzer()
print("API Ready!")


@app.route('/', methods=['GET'])
def home():
    """API home endpoint"""
    return jsonify({
        'message': 'Text Emotion Analysis API',
        'status': 'running',
        'endpoints': {
            '/analyze': 'POST - Analyze single text',
            '/analyze-batch': 'POST - Analyze multiple texts',
            '/health': 'GET - Check API health'
        }
    })


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': 'loaded'
    })


@app.route('/analyze', methods=['POST'])
def analyze_text():
    """
    Analyze emotion from text
    
    Expected JSON input:
    {
        "text": "Your text here"
    }
    
    Returns emotion analysis results
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'No text provided',
                'message': 'Please send JSON with "text" field'
            }), 400
        
        text = data['text']
        
        # Analyze the text
        result = analyzer.analyze_text(text)
        
        return jsonify({
            'success': True,
            'data': result
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/analyze-batch', methods=['POST'])
def analyze_batch():
    """
    Analyze emotions from multiple texts
    
    Expected JSON input:
    {
        "texts": ["text1", "text2", "text3"]
    }
    
    Returns individual and aggregated analysis
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({
                'error': 'No texts provided',
                'message': 'Please send JSON with "texts" array'
            }), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({
                'error': 'Invalid format',
                'message': 'texts must be an array'
            }), 400
        
        # Analyze each text
        individual_results = []
        emotion_aggregate = {}
        
        for text in texts:
            result = analyzer.analyze_text(text)
            individual_results.append(result)
            
            if 'all_emotions' in result:
                for emotion, score in result['all_emotions'].items():
                    emotion_aggregate[emotion] = emotion_aggregate.get(emotion, 0) + score
        
        # Calculate average
        if texts:
            for emotion in emotion_aggregate:
                emotion_aggregate[emotion] /= len(texts)
            
            dominant_emotion = max(emotion_aggregate, key=emotion_aggregate.get)
            confidence = emotion_aggregate[dominant_emotion]
            music_mood = analyzer.emotion_to_mood.get(dominant_emotion, 'calm')
        else:
            dominant_emotion = 'neutral'
            confidence = 0.0
            music_mood = 'calm'
        
        return jsonify({
            'success': True,
            'data': {
                'individual_results': individual_results,
                'aggregated_result': {
                    'dominant_emotion': dominant_emotion,
                    'confidence': round(confidence, 3),
                    'music_mood': music_mood,
                    'all_emotions': {k: round(v, 3) for k, v in emotion_aggregate.items()},
                    'num_texts_analyzed': len(texts)
                }
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Starting Text Emotion Analysis API Server")
    print("="*60)
    print("\nAPI will be available at: http://localhost:5000")
    print("\nEndpoints:")
    print("  - GET  /          : API information")
    print("  - GET  /health    : Health check")
    print("  - POST /analyze   : Analyze single text")
    print("  - POST /analyze-batch : Analyze multiple texts")
    print("\n" + "="*60 + "\n")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)