# backend/app/main.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .services.classifier_service import ClassifierService
from .services.weighted_classifier_service import WeightedClassifierService

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize classifier services
classifier_service = ClassifierService()
weighted_classifier_service = WeightedClassifierService()

class TextRequest(BaseModel):
    text: str
    model_type: str = "scratch_naive_bayes"

class ClassificationResponse(BaseModel):
    category: str
    confidence: float

class BiasRequest(BaseModel):
    text: str
    with_aspects: bool = False

class BiasResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: list
    aspect_prediction: str
    aspect_confidence: float
    aspect_probabilities: dict

class WeightedBiasResponse(BaseModel):
    bias_prediction: str
    bias_confidence: float
    bias_probabilities: dict
    aspect_prediction: str
    aspect_description: str
    aspect_confidence: float
    aspect_probabilities: dict
    model_type: str
    model_version: str

class ComparisonResponse(BaseModel):
    regular_model: dict
    weighted_model: dict
    comparison_available: bool
    differences: dict = None
    error: str = None

@app.post("/api/classify", response_model=ClassificationResponse)
async def classify_text(request: TextRequest):
    print(f"Text: {request.text}")
    print(f"Model type: {request.model_type}")
    try:
        result = classifier_service.classify_text(
            text=request.text,
            model_type=request.model_type
        )

        print(f"Classification result: {result['category']}")
        #print(f"Result types: {type(result['category'])}, {type(result['confidence'])}")
        #return result
        #numeric_category = int(result['category'])  # Convert numpy.int64 to Python int
        #category_name = CATEGORY_MAPPINGS.get(numeric_category, "Unknown Category")

         # Convert numpy types to Python native types
        return ClassificationResponse(
            category=result['category'],
            #category=category_name,
            confidence=float(result['confidence'])
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/detect-bias-aspects", response_model=BiasResponse)
async def detect_bias_aspects(request: BiasRequest):
    print(f"Analyzing text for bias: {request.text[:100]}...")
    print(f"Analyzing aspects bias: {request.with_aspects}")

    try:
        result = classifier_service.detect_bias(text=request.text, with_aspects=True)
        print(f"Bias detection result: {type(result['prediction'])}")
        return BiasResponse(
            prediction=result['prediction'],
            confidence=float(result['confidence']),
            probabilities=result['probabilities'],
            aspect_prediction=result['aspect_prediction'],
            aspect_confidence=float(result['aspect_confidence']),
            aspect_probabilities=result['aspect_probabilities']
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/detect-bias-weighted", response_model=WeightedBiasResponse)
async def detect_bias_weighted(request: BiasRequest):
    """Detect bias using weighted class approach"""
    print(f"Analyzing text with weighted model: {request.text[:100]}...")
    
    try:
        result = weighted_classifier_service.classify_bias_weighted(request.text)
        
        if 'error' in result:
            raise HTTPException(status_code=500, detail=result['error'])
        
        return WeightedBiasResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/compare-models", response_model=ComparisonResponse)
async def compare_models(request: BiasRequest):
    """Compare regular and weighted model predictions"""
    print(f"Comparing models for text: {request.text[:100]}...")
    
    try:
        # Get regular model prediction
        regular_result = classifier_service.detect_bias(text=request.text, with_aspects=True)
        
        # Get comparison with weighted model
        comparison = weighted_classifier_service.compare_predictions(request.text, regular_result)
        
        return ComparisonResponse(**comparison)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/model-info")
async def get_model_info():
    """Get information about loaded models"""
    try:
        regular_info = {
            'regular_models': {
                'bias_detector': {
                    'loaded': classifier_service.bias_detector is not None,
                    'model_type': 'DistilBERT Multi-Head',
                    'bias_classes': 3,
                    'aspect_classes': 34
                }
            }
        }
        
        weighted_info = weighted_classifier_service.get_model_info()
        
        return {**regular_info, **weighted_info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))