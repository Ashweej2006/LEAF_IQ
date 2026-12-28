export interface CropInfo {
  key: string;
  display_name: string;
  build_order: number;
  status: "trained" | "ready" | "coming_soon" | string;
  has_healthy: boolean | null;
  note: string;
  classes?: string[];
  confidence_threshold?: number;
  test_accuracy?: number | null;
  backbone?: string;
  num_classes?: number;
  latency_ms?: number | null;
  dataset_source?: string;
}

export interface MultimodalOption {
  key: string;
  label: string;
}

export interface MultimodalStatus {
  engine: "offline_kb" | "ollama" | "gemini" | string;
  engine_label: string;
  offline_ready: boolean;
  vision_enabled: boolean;
  modalities: MultimodalOption[];
  options: {
    plant_parts: MultimodalOption[];
    weather_options: MultimodalOption[];
    growth_stages: MultimodalOption[];
    symptom_tags: string[];
  };
}

export interface MultimodalContextInput {
  plant_part: string;
  weather: string;
  growth_stage: string;
  symptoms: string[];
  symptom_text: string;
}

export interface MultimodalAssessment {
  has_context: boolean;
  agreement_status: "consistent" | "partial" | "mismatch" | "uncertain" | "context_recorded" | "not_provided" | string;
  agreement_label: string;
  risk_level: "low" | "moderate" | "high" | "unknown" | string;
  risk_label: string;
  notes: string[];
  inputs: MultimodalContextInput;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  engineLabel?: string;
  sources?: string[];
  timestamp: string;
}

export interface PredictionResult {
  crop: string;
  crop_display: string;
  predicted_class: string;
  predicted_label: string;
  confidence: number;
  threshold: number;
  is_uncertain: boolean;
  is_healthy: boolean;
  probabilities: Record<string, number>;
  pathogen: string;
  advisory_title: string;
  prevention_steps: string[];
  sources: string[];
  disclaimer: string;
  latency_ms: number;
  backend: string;
  backbone: string;
  timestamp: string;
  time_short: string;
  gradcam_url: string | null;
  multimodal?: MultimodalAssessment;
  model_metadata: {
    test_accuracy: number | null;
    macro_recall: number | null;
    num_classes: number;
    has_healthy: boolean;
    dataset_source: string;
  };
}

export interface PerClassMetric {
  display_label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
  meets_85_recall_target: boolean;
}

export interface CropMetrics {
  crop: string;
  display_name: string;
  backbone: string;
  test_count: number;
  val_count: number;
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  tuned_threshold: number;
  test_selective_at_tuned: {
    threshold: number;
    coverage: number;
    accepted_count: number;
    abstained_count: number;
    selective_accuracy: number;
  };
  latency: {
    onnx_cpu_ms_median?: number;
  };
  per_class: Record<string, PerClassMetric>;
  confusion_matrix_url: string | null;
  training_curves_url: string | null;
  note: string;
}

export interface ScanHistoryEntry {
  scanId: string;
  time: string;
  crop: string;
  label: string;
  confidence: number;
  uncertain: boolean;
  isHealthy: boolean;
}
