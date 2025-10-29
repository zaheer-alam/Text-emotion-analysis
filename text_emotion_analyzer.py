"""
Text Emotion Analysis Module
Detects emotions from text input using pre-trained transformer model
"""

from transformers import pipeline
import numpy as np
from typing import Dict, List, Tuple

class TextEmotionAnalyzer:
    def __init__(self):
        """Initialize the emotion detection pipeline"""
        print("Loading emotion detection model...")
        # Using a pre-trained emotion classification model
        self.classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None  # Return all emotion scores
        )
        print("Model loaded successfully!")
        
        # Mapping emotions to music moods
        self.emotion_to_mood = {
            'joy': 'happy',
            'sadness': 'sad',
            'anger': 'aggressive',
            'fear': 'calm',
            'surprise': 'energetic',
            'disgust': 'aggressive',
            'neutral': 'calm'
        }
    
    def analyze_text(self, text: str) -> Dict:
        """
        Analyze emotion from text input
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            dict: Contains dominant emotion, confidence, all scores, and music mood
        """
        if not text or len(text.strip()) == 0:
            return {
                'error': 'Empty text provided',
                'dominant_emotion': 'neutral',
                'confidence': 0.0,
                'music_mood': 'calm'
            }
        
        # Get emotion predictions
        results = self.classifier(text)[0]
        
        # Sort by score to get dominant emotion
        results_sorted = sorted(results, key=lambda x: x['score'], reverse=True)
        
        dominant = results_sorted[0]
        dominant_emotion = dominant['label']
        confidence = dominant['score']
        
        # Get corresponding music mood
        music_mood = self.emotion_to_mood.get(dominant_emotion, 'calm')
        
        # Prepare all emotion scores
        all_emotions = {item['label']: round(item['score'], 3) for item in results}
        
        return {
            'dominant_emotion': dominant_emotion,
            'confidence': round(confidence, 3),
            'music_mood': music_mood,
            'all_emotions': all_emotions,
            'text_analyzed': text[:100] + '...' if len(text) > 100 else text
        }
    
    def analyze_multiple_texts(self, texts: List[str]) -> Dict:
        """
        Analyze emotions from multiple text inputs and aggregate
        Useful for analyzing chat history or multiple messages
        
        Args:
            texts (list): List of text strings
            
        Returns:
            dict: Aggregated emotion analysis
        """
        if not texts:
            return self.analyze_text("")
        
        all_results = [self.analyze_text(text) for text in texts]
        
        # Aggregate emotions by averaging scores
        emotion_aggregate = {}
        for result in all_results:
            if 'all_emotions' in result:
                for emotion, score in result['all_emotions'].items():
                    emotion_aggregate[emotion] = emotion_aggregate.get(emotion, 0) + score
        
        # Average the scores
        for emotion in emotion_aggregate:
            emotion_aggregate[emotion] /= len(all_results)
        
        # Find dominant emotion
        dominant_emotion = max(emotion_aggregate, key=emotion_aggregate.get)
        confidence = emotion_aggregate[dominant_emotion]
        music_mood = self.emotion_to_mood.get(dominant_emotion, 'calm')
        
        return {
            'dominant_emotion': dominant_emotion,
            'confidence': round(confidence, 3),
            'music_mood': music_mood,
            'all_emotions': {k: round(v, 3) for k, v in emotion_aggregate.items()},
            'num_texts_analyzed': len(texts)
        }
    
    def get_top_emotions(self, text: str, top_n: int = 3) -> List[Tuple[str, float]]:
        """
        Get top N emotions from text
        
        Args:
            text (str): Input text
            top_n (int): Number of top emotions to return
            
        Returns:
            list: List of tuples (emotion, score)
        """
        result = self.analyze_text(text)
        if 'error' in result:
            return [('neutral', 0.0)]
        
        sorted_emotions = sorted(
            result['all_emotions'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_emotions[:top_n]


# Demo and Testing
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = TextEmotionAnalyzer()
    
    # Test cases
    test_texts = [
        "I am so happy today! Everything is going great!",
        "I feel terrible and sad. Nothing seems to work.",
        "This is absolutely frustrating! I can't believe this happened.",
        "I'm feeling okay, nothing special today.",
        "Wow! That was unexpected and amazing!"
    ]
    
    print("\n" + "="*60)
    print("TEXT EMOTION ANALYSIS DEMO")
    print("="*60 + "\n")
    
    for i, text in enumerate(test_texts, 1):
        print(f"Test {i}: {text}")
        result = analyzer.analyze_text(text)
        print(f"  → Emotion: {result['dominant_emotion']} "
              f"(confidence: {result['confidence']})")
        print(f"  → Music Mood: {result['music_mood']}")
        print(f"  → All emotions: {result['all_emotions']}")
        print()
    
    # Test multiple texts aggregation
    print("\n" + "="*60)
    print("MULTIPLE TEXTS AGGREGATION")
    print("="*60 + "\n")
    
    multi_result = analyzer.analyze_multiple_texts(test_texts)
    print(f"Analyzed {multi_result['num_texts_analyzed']} texts")
    print(f"Overall dominant emotion: {multi_result['dominant_emotion']}")
    print(f"Confidence: {multi_result['confidence']}")
    print(f"Recommended music mood: {multi_result['music_mood']}")
    print(f"Emotion distribution: {multi_result['all_emotions']}")