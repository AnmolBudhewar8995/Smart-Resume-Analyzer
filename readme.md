# Smart Resume Analyzer

A web-based application that analyzes resumes against job descriptions using natural language processing to provide match scores, skill matches, and supporting evidence.

## Features

- **Resume Upload**: Upload PDF resumes for analysis
- **Job Description Input**: Enter or paste job descriptions
- **Match Scoring**: Calculate similarity scores between resume and job description
- **Skill Matching**: Identify matching and missing skills
- **Supporting Sentences**: Extract relevant sentences from the resume
- **Model Training**: Generate synthetic data and train the matching model

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd smart-resume-analyzer
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download required NLTK data (optional, fallback available):
```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

5. Download spaCy model (optional):
```bash
python -m spacy download en_core_web_sm
```

## Usage

### Running the Web App

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501` to access the application.

### Training the Model

```bash
python src/train_model.py
```

This will generate synthetic training data and train the resume-job matching model.

## Project Structure

```
smart-resume-analyzer/
├── app.py                 # Main Streamlit application
├── src/
│   ├── parser.py          # PDF text extraction and entity recognition
│   ├── features.py        # Feature extraction and similarity calculations
│   ├── predict.py         # Model prediction logic
│   ├── train_model.py     # Model training with synthetic data
│   └── utils_io.py        # Utility functions for I/O operations
├── Skillsets/
│   └── skill.txt          # List of skills for matching
├── requirements.txt       # Python dependencies
├── model.pkl              # Trained model (generated after training)
├── vectorizer.pkl         # TF-IDF vectorizer (generated after training)
└── README.md              # This file
```

## Dependencies

- streamlit: Web application framework
- spacy: Natural language processing (optional)
- sentence-transformers: Sentence embeddings
- scikit-learn: Machine learning algorithms
- nltk: Text processing (optional)
- lorem: Synthetic text generation
- PyPDF2: PDF text extraction
- numpy: Numerical computations
- pandas: Data manipulation

## How It Works

1. **Text Extraction**: PDFs are parsed to extract text content
2. **Preprocessing**: Text is cleaned and processed
3. **Feature Extraction**:
   - TF-IDF vectors for text similarity
   - Sentence embeddings for semantic similarity
   - Skill matching against predefined skill sets
4. **Scoring**: Cosine similarity and other metrics to score resume-JD matches
5. **Results**: Display match percentage, matched skills, and supporting sentences

## Model Training

The application uses a machine learning model trained on synthetic resume and job description pairs. The training process:

1. Generates synthetic resumes and job descriptions using lorem ipsum
2. Creates positive and negative examples
3. Trains a classifier to predict match scores
4. Uses TF-IDF and additional features for prediction

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Troubleshooting

- **spaCy Import Errors**: The app gracefully handles missing spaCy installations
- **NLTK Data Issues**: Fallback sentence splitting is used if NLTK data is unavailable
- **PDF Parsing**: Ensure PDFs are text-based, not image-based

## Future Enhancements

- Support for more file formats (DOCX, TXT)
- Advanced NLP features with named entity recognition
- User authentication and resume storage
- Batch processing capabilities
- Integration with job boards APIs
