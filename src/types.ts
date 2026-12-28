export type RecommendedAction = 'IGNORE' | 'LOG' | 'DISPATCH_AUTHORITIES';
export type ThreatStatus = 'BENIGN' | 'SUSPICIOUS' | 'CRITICAL';
export type SubjectType = 'PERSON' | 'VEHICLE';

export interface SubjectTracked {
  type: SubjectType;
  description: string;
  concealment_detected: boolean;
}

export interface SecurityEvent {
  classification: ThreatStatus;
  threat_level: number;
  confidence_score: number;
  spatial_coordinates: { x: number; y: number };
  timestamps: {
    event_onset: string;
    event_conclusion: string;
  };
  subjects_tracked: SubjectTracked[];
  action_required: RecommendedAction;
  soc_justification: string;
}

export interface FileSecurityAnalysis {
  camera_id: string;
  analysis_status: 'SUCCESS' | 'NO_ANOMALY';
  events: SecurityEvent[];
}

export interface BoundingBox {
  box_2d: [number, number, number, number];
  label: string;
  is_primary: boolean;
  threat_contribution: string;
}

export interface LiveSecurityAnalysis {
  analysis: {
    subjects_detected: string[];
    primary_activity: string;
    is_authorized_behavior: boolean;
    confidence_score: number;
    subjects: BoundingBox[];
    audio_analysis?: {
      detected_sounds: string[];
      threat_level: number;
      description: string;
    };
  };
  threat_assessment: {
    level: number;
    indicators: string[];
    status: ThreatStatus;
  };
  recommendation: {
    action: RecommendedAction;
    justification: string;
  };
}

export interface ThreatEvent {
  id: string;
  timestamp: Date;
  snapshot: string;
  analysis: LiveSecurityAnalysis;
}

export type EngineProvider = 'gemini' | 'local';

export interface StandardVideoMetadata {
  duration: number | null;
  fps: number | null;
  resolution: string | null;
  total_frames: number | null;
  processed_frames: number;
  sample_fps: number | null;
}

export interface StandardDetection {
  timestamp: number;
  class: string;
  confidence: number;
  bbox: [number, number, number, number];
  track_id: number | null;
  frame_index?: number | null;
}

export interface StandardThreatAssessment {
  status: 'not_evaluated' | 'benign' | 'suspicious' | 'critical';
  threat_level?: number | null;
  reason: string;
  action_required?: string | null;
  events?: Record<string, unknown>[];
}

export interface StandardPerformanceMetrics {
  processing_time_ms: number;
  average_inference_time_ms: number;
  p50_latency_ms?: number | null;
  p95_latency_ms?: number | null;
  effective_fps?: number | null;
  model_startup_time_ms?: number | null;
  peak_memory_mb?: number | null;
  failed_requests: number;
}

export interface StandardAnalysisResponse {
  provider: EngineProvider;
  analysis_type: string;
  status: 'success' | 'empty' | 'error';
  model: string;
  device: string;
  video_metadata: StandardVideoMetadata;
  detections: StandardDetection[];
  unique_tracks: number;
  class_counts: Record<string, number>;
  threat_assessment: StandardThreatAssessment;
  performance: StandardPerformanceMetrics;
  limitations: string[];
  raw_provider_output?: Record<string, unknown> | null;
  error?: string | null;
}

export interface ProviderStatus {
  available: boolean;
  model: string;
  device?: string | null;
  mps_available?: boolean | null;
  capabilities: string[];
  limitations: string[];
  error?: string | null;
}

export interface BackendHealthResponse {
  status: 'healthy' | 'degraded' | 'error';
  local: ProviderStatus;
  gemini: ProviderStatus;
  ollama: ProviderStatus;
  busy: boolean;
}
