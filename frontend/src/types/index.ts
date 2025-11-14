export interface ClassificationRequest {
  text: string;
  model_type: string;
}

export interface ClassificationResponse {
  category: string;
  confidence: number;
}

export interface ModelOption {
  value: string;
  label: string;
}

export interface BiasRequest {
  text: string;
  with_aspects?: boolean;
}

export interface BiasResponse {
  prediction: string;
  confidence: number;
  probabilities: number[];
  aspect_prediction: string;
  aspect_confidence: number;
  aspect_probabilities: Record<string, number>;
}