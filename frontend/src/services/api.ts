import { ClassificationRequest, ClassificationResponse, BiasRequest, BiasResponse } from '@/types';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export const classifyText = async (
  request: ClassificationRequest
): Promise<ClassificationResponse> => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/classify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      throw new Error('Classification failed');
    }

    return await response.json();
  } catch (error) {
    console.error('Classification error:', error);
    throw error;
  }
};

export const detectBias = async (
  request: BiasRequest
): Promise<BiasResponse> => {
  try {
    const response = await fetch(`${API_BASE_URL}/api/detect-bias-weighted`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      throw new Error('Bias detection failed');
    }

    return await response.json();
  } catch (error) {
    console.error('Bias detection error:', error);
    throw error;
  }
};