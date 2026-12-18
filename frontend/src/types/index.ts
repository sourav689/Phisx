export type ModelKey = "decision_tree" | "random_forest" | "knn" | "hard_voting_ensemble";

export interface Health {
  status: string;
  message: string;
  models_loaded: boolean;
  dataset_available: boolean;
  missing_artifacts: string[];
  load_error: string | null;
}

export interface TrainStatus {
  state: "idle" | "running" | "completed" | "failed";
  stage: string | null;
  message: string;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
}

export interface DatasetInfo {
  status: string;
  dataset_available: boolean;
  filename: string;
  expected_location: string;
  models_trained: boolean;
  selected_features: string[];
  training_status: TrainStatus;
  message?: string;
  valid?: boolean;
  validation_errors?: string[];
  n_records?: number;
  n_features?: number;
  target_column?: string;
  class_distribution?: { phishing: number; legitimate: number };
  missing_values?: number;
  duplicate_records?: number;
  invalid_values?: number;
  feature_names?: string[];
}

export interface FeatureDef {
  name: string;
  allowed_values: number[] | null;
  selected: boolean | null;
  mutual_info_score: number | null;
  description: string | null;
}

export interface FeaturesResponse {
  n_original: number;
  n_selected: number;
  models_trained: boolean;
  original_features: FeatureDef[];
  selected_features: string[];
  note: string;
}

export interface ConfusionMatrix {
  labels: string[];
  matrix: number[][];
  true_positive_phishing: number;
  false_negative_phishing: number;
  false_positive_phishing: number;
  true_negative_legitimate: number;
}

export interface ModelResult {
  key: ModelKey;
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  training_time_s: number;
  prediction_time_s: number;
  confusion_matrix: ConfusionMatrix;
}

export interface EvaluationResponse {
  trained_at: string;
  n_train: number;
  n_test: number;
  positive_class: string;
  n_selected_features: number;
  models: ModelResult[];
}

export interface TrainResponse {
  message: string;
  n_records: number;
  n_train: number;
  n_test: number;
  n_original_features: number;
  n_selected_features: number;
  selected_features: string[];
  models: { key: ModelKey; name: string }[];
  results: ModelResult[];
  total_seconds: number;
  trained_at: string;
}

export type Predictions = Record<ModelKey, "Phishing" | "Legitimate">;

export interface PredictResponse {
  predictions: Predictions;
  final_prediction: "Phishing" | "Legitimate";
}

export interface BatchRow extends Predictions {
  record_id: string | number;
}

export interface BatchResponse {
  count: number;
  phishing_count: number;
  legitimate_count: number;
  ignored_columns: string[];
  results: BatchRow[];
}
