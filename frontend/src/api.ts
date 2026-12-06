
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export interface ModelInfo {
  model_name: string;
  vocabulary_size: number;
  max_sequence_length: number;
  number_of_layers: number;
  number_of_attention_heads: number;
  embedding_dimension: number;
  device: string;
}

export interface PredictionCandidate {
  token_id: number;
  token: string;
  logit: number;
  probability: number;
}

export interface PredictionResponse {
  prompt: string;
  top_k: number;
  temperature: number;
  predictions: PredictionCandidate[];
}

export interface AttentionResponse {
  prompt: string;
  block_index: number;
  sequence_length: number;
  number_of_heads: number;
  attention_weights: number[][][];
}

async function request<T>(
  endpoint: string,
  options?: RequestInit,
): Promise<T> {
  let response: Response;

  try {
    response = await fetch(`${API_BASE_URL}${endpoint}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...options?.headers,
      },
    });
  } catch {
    throw new Error(
      `Cannot reach the CoastMind API at ${API_BASE_URL}. Check that the FastAPI server is running.`,
    );
  }

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API request failed (${response.status}): ${detail}`);
  }

  return (await response.json()) as T;
}

export function getModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>("/model-info");
}

export function predictNextToken(
  prompt: string,
  topK: number,
  temperature: number,
): Promise<PredictionResponse> {
  return request<PredictionResponse>("/predict", {
    method: "POST",
    body: JSON.stringify({
      prompt,
      top_k: topK,
      temperature,
    }),
  });
}

export function getAttention(
  prompt: string,
  blockIndex: number,
): Promise<AttentionResponse> {
  return request<AttentionResponse>("/attention", {
    method: "POST",
    body: JSON.stringify({
      prompt,
      block_index: blockIndex,
    }),
  });
}


export interface ResearchSource {
  title: string;
  source_name: string;
  url: string;
}

export interface ResearchResponse {
  question: string;
  answer: string;
  input_tokens: number;
  output_tokens: number;
  context_limit: number;
  model_name: string;
  device: string;
  used_context: boolean;
  sources: ResearchSource[];
  retrieved_chunks: number;
}


export function askResearchQuestion(
  question: string,
  topK: number = 3,
  maxNewTokens: number = 400,
): Promise<ResearchResponse> {
  return request<ResearchResponse>("/research/ask", {
    method: "POST",
    body: JSON.stringify({
      question,
      top_k: topK,
      max_new_tokens: maxNewTokens,
    }),
  });
}
