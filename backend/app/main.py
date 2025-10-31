# backend/app/main.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .services.classifier_service import ClassifierService

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize classifier service
classifier_service = ClassifierService()

class TextRequest(BaseModel):
    text: str
    model_type: str = "scratch_naive_bayes"

class ClassificationResponse(BaseModel):
    category: str
    confidence: float

class BiasRequest(BaseModel):
    text: str

class BiasResponse(BaseModel):
    prediction: str
    # confidence: float
    # probabilities: dict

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

@app.post("/api/detect-bias", response_model=BiasResponse)
async def detect_bias(request: BiasRequest):
    print(f"Analyzing text for bias: {request.text[:100]}...")
    try:
        result = classifier_service.detect_bias(text=request.text)
        print(f"Bias detection result: {type(result['prediction'])}")
        return BiasResponse(
            prediction=result['prediction'],
            # confidence=float(result['confidence']),
            # probabilities=result['probabilities']
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))