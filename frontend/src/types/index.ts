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