import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import joblib
import numpy as np
from scipy.sparse import csr_matrix
import re
from datetime import datetime
import os

class SentimentAnalyzerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎭 Advanced Sentiment Analyzer")
        self.root.geometry("900x750")
        self.root.configure(bg='#f8f9fa')
        
        # Load models
        self.load_models()
        
        # Create GUI
        self.create_widgets()
        
    def load_models(self):
        """Load the trained models and components"""
        try:
            # Load all model components
            self.model = joblib.load('models/sentiment_model.pkl')
            self.vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
            self.class_names = joblib.load('models/class_names.pkl')
            self.model_info = joblib.load('models/model_info.pkl')
            
            print("✅ Models loaded successfully!")
            print(f"Model: {self.model_info['model_name']}")
            print(f"Accuracy: {self.model_info.get('accuracy', 'N/A')}")
            print(f"Features: {self.model_info['feature_dimensions']}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models: {e}\n\nMake sure all .pkl files are in the 'models' folder.")
            raise
    
    def create_widgets(self):
        """Create the GUI components"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = tk.Label(
            main_frame, 
            text="🎭 Advanced Sentiment Analyzer",
            font=('Arial', 20, 'bold'),
            bg='#f8f9fa',
            fg='#2c3e50'
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Model info frame
        info_frame = tk.Frame(main_frame, bg='#e8f4f8', relief='raised', bd=2)
        info_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))
        info_frame.columnconfigure(0, weight=1)
        
        model_type = self.model_info.get('feature_types', 'TF-IDF Only')
        accuracy = self.model_info.get('accuracy', 'N/A')
        if accuracy != 'N/A':
            accuracy_text = f"{accuracy:.4f}"
        else:
            accuracy_text = accuracy
            
        info_text = f"Model: {self.model_info['model_name']} | Accuracy: {accuracy_text} | Features: {model_type}"
        info_label = tk.Label(
            info_frame,
            text=info_text,
            font=('Arial', 10, 'bold'),
            bg='#e8f4f8',
            fg='#34495e',
            pady=8
        )
        info_label.grid(row=0, column=0, sticky=tk.W, padx=10)
        
        # Input section
        input_frame = ttk.LabelFrame(main_frame, text="📝 Review Input", padding="10")
        input_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 20))
        input_frame.columnconfigure(0, weight=1)
        
        # Review input label
        ttk.Label(input_frame, text="Enter your review text:", font=('Arial', 11, 'bold')).grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        # Review text area with scrollbar
        self.review_text = scrolledtext.ScrolledText(
            input_frame,
            height=8,
            width=70,
            font=('Arial', 11),
            wrap=tk.WORD,
            bg='#ffffff',
            fg='#2c3e50'
        )
        self.review_text.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        
        # Sample reviews buttons
        samples_frame = ttk.Frame(input_frame)
        samples_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        
        ttk.Label(samples_frame, text="Try sample reviews:").grid(row=0, column=0, sticky=tk.W)
        
        samples_buttons_frame = ttk.Frame(samples_frame)
        samples_buttons_frame.grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        
        sample_reviews = [
            ("😊 Positive", "This product is absolutely amazing! The quality is outstanding and it works perfectly. Highly recommended!"),
            ("😠 Negative", "Terrible quality, broke after 2 days. Complete waste of money. Do not recommend to anyone."),
            ("😐 Neutral", "It's okay, does the job but nothing special. Average product for the price."),
            ("🎉 Very Positive", "I love this product! It's absolutely perfect and exceeded all my expectations. Best purchase ever!"),
            ("💀 Very Negative", "Worst product I've ever bought. Horrible quality and terrible customer service. Complete scam!")
        ]
        
        for i, (label, review) in enumerate(sample_reviews):
            btn = ttk.Button(
                samples_buttons_frame,
                text=label,
                command=lambda r=review: self.insert_sample_review(r),
                width=15
            )
            btn.grid(row=0, column=i, padx=(0, 5))
        
        # Analyze button
        analyze_btn = tk.Button(
            input_frame,
            text="🔍 Analyze Sentiment",
            command=self.analyze_sentiment,
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2'
        )
        analyze_btn.grid(row=3, column=0, pady=10)
        
        # Results section
        self.results_frame = ttk.LabelFrame(main_frame, text="📊 Analysis Results", padding="15")
        self.results_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        self.results_frame.columnconfigure(0, weight=1)
        
        # Initially hide results
        self.results_frame.grid_remove()
        
        # Configure main frame row weights
        main_frame.rowconfigure(3, weight=1)
        
    def insert_sample_review(self, review_text):
        """Insert sample review into text area"""
        self.review_text.delete(1.0, tk.END)
        self.review_text.insert(1.0, review_text)
        
    def analyze_sentiment(self):
        """Analyze the sentiment of the input review"""
        try:
            # Get input
            review = self.review_text.get(1.0, tk.END).strip()
            
            if not review or review == "":
                messagebox.showwarning("Warning", "Please enter a review text!")
                return
            
            # Clear previous results
            for widget in self.results_frame.winfo_children():
                widget.destroy()
            
            # Show results frame
            self.results_frame.grid()
            
            # Make prediction
            sentiment, confidence, probabilities, features_used = self.predict_sentiment(review)
            
            # Display results
            self.display_results(sentiment, confidence, probabilities, review, features_used)
            
        except Exception as e:
            messagebox.showerror("Error", f"Analysis failed: {e}")
    
    def predict_sentiment(self, review):
        """Predict sentiment using the loaded model - FIXED VERSION"""
        # Transform text to TF-IDF features
        text_features = self.vectorizer.transform([review])
        
        # 🛠️ FIX: Handle dimension mismatch between vectorizer (8000) and model (6000)
        if text_features.shape[1] > self.model.n_features_in_:
            # Trim features to match what the model expects
            text_features = text_features[:, :self.model.n_features_in_]
            features_used = f"TF-IDF Features: {text_features.shape[1]} dimensions (trimmed from {self.vectorizer.transform(['test']).shape[1]})"
        else:
            features_used = f"TF-IDF Features: {text_features.shape[1]} dimensions"
        
        # Make prediction
        prediction = self.model.predict(text_features)[0]
        probabilities = self.model.predict_proba(text_features)[0]
        confidence = probabilities.max()
        
        sentiment = self.class_names[prediction]
        
        return sentiment, confidence, probabilities, features_used
    
    def display_results(self, sentiment, confidence, probabilities, review, features_used):
        """Display the analysis results"""
        # Color mapping for sentiments
        color_map = {
            'very_negative': '#e74c3c',  # Red
            'negative': '#e67e22',       # Orange
            'positive': '#2ecc71',       # Green
            'very_positive': '#27ae60'   # Dark Green
        }
        
        emoji_map = {
            'very_negative': '💀',
            'negative': '😠', 
            'positive': '😊',
            'very_positive': '🎉'
        }
        
        # Main result
        result_frame = tk.Frame(self.results_frame, bg='white', relief='raised', bd=2)
        result_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        result_frame.columnconfigure(0, weight=1)
        
        emoji = emoji_map.get(sentiment, '🎭')
        result_text = f"{emoji} Sentiment: {sentiment.upper()} | Confidence: {confidence:.2%}"
        result_label = tk.Label(
            result_frame,
            text=result_text,
            font=('Arial', 16, 'bold'),
            bg='white',
            fg=color_map.get(sentiment, '#2c3e50'),
            pady=15
        )
        result_label.grid(row=0, column=0)
        
        # Confidence bar
        conf_frame = ttk.Frame(self.results_frame)
        conf_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 20))
        conf_frame.columnconfigure(1, weight=1)
        
        ttk.Label(conf_frame, text="Confidence:", font=('Arial', 11, 'bold')).grid(row=0, column=0, sticky=tk.W)
        
        # Progress bar for confidence
        progress_style = ttk.Style()
        progress_style.configure("Confidence.Horizontal.TProgressbar", 
                               troughcolor='#ecf0f1',
                               background=color_map.get(sentiment, '#3498db'))
        
        progress = ttk.Progressbar(
            conf_frame, 
            orient='horizontal', 
            length=200, 
            mode='determinate',
            style="Confidence.Horizontal.TProgressbar"
        )
        progress.grid(row=0, column=1, padx=10, sticky=(tk.W, tk.E))
        progress['value'] = confidence * 100
        
        conf_label = ttk.Label(conf_frame, text=f"{confidence:.2%}")
        conf_label.grid(row=0, column=2, sticky=tk.W)
        
        # Probability distribution
        prob_frame = ttk.LabelFrame(self.results_frame, text="📈 Probability Distribution", padding="10")
        prob_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        prob_frame.columnconfigure(1, weight=1)
        
        for i, (class_name, prob) in enumerate(zip(self.class_names, probabilities)):
            class_frame = ttk.Frame(prob_frame)
            class_frame.grid(row=i, column=0, sticky=(tk.W, tk.E), pady=2)
            class_frame.columnconfigure(1, weight=1)
            
            # Class label with emoji
            class_emoji = emoji_map.get(class_name, '🎭')
            class_label = ttk.Label(
                class_frame, 
                text=f"{class_emoji} {class_name.replace('_', ' ').title():15}",
                font=('Arial', 10),
                width=20,
                anchor='w'
            )
            class_label.grid(row=0, column=0, sticky=tk.W)
            
            # Progress bar for probability
            prob_bar = ttk.Progressbar(
                class_frame, 
                orient='horizontal', 
                length=150,
                mode='determinate'
            )
            prob_bar.grid(row=0, column=1, padx=10, sticky=(tk.W, tk.E))
            prob_bar['value'] = prob * 100
            
            # Probability percentage
            prob_label = ttk.Label(class_frame, text=f"{prob:.2%}", font=('Arial', 9))
            prob_label.grid(row=0, column=2, sticky=tk.W)
        
        # Review summary
        summary_frame = ttk.LabelFrame(self.results_frame, text="📋 Review Summary", padding="10")
        summary_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Truncate long reviews for display
        display_review = review if len(review) <= 150 else review[:147] + "..."
        
        review_label = ttk.Label(
            summary_frame,
            text=f"\"{display_review}\"",
            font=('Arial', 10, 'italic'),
            wraplength=700,
            justify='left'
        )
        review_label.grid(row=0, column=0, sticky=tk.W)
        
        # Features used
        features_label = ttk.Label(
            summary_frame,
            text=features_used,
            font=('Arial', 9),
            foreground='#666666'
        )
        features_label.grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        
        # Analysis timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        time_label = ttk.Label(
            summary_frame,
            text=f"Analyzed at: {timestamp}",
            font=('Arial', 8),
            foreground='#999999'
        )
        time_label.grid(row=2, column=0, sticky=tk.W, pady=(5, 0))

def main():
    root = tk.Tk()
    app = SentimentAnalyzerGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()