export interface WeatherInfo {
  temp_c: number;
  rh_pct: number;
  wind_speed_kmh: number;
  wind_to_deg: number;
  ux: number;
  uy: number;
  cloud_cover_pct: number;
  precip_mm: number;
  antecedent_rain_72h_mm?: number;
  vpd_kpa?: number;
  soil_moisture?: number;
}

export interface MinerForecastItem {
  uid: number;
  miner_name: string;
  model_family: string;
  weight: number;
  commitment_hash: string;
  prob_grid: number[][] | null;
  prob_grid_sealed?: boolean;
}

export interface WeatherOutlookStep {
  offset_h: number;
  utc_iso: string;
  temp_c: number;
  rh_pct: number;
  wind_speed_kmh: number;
  wind_to_deg: number;
  precip_3h_mm: number;
  cloud_cover_pct: number;
}

export interface WindShiftAlert {
  detected: boolean;
  at_hour?: number | null;
  from_compass?: string;
  to_compass?: string;
  speed_kmh?: number;
  summary: string;
}

export interface WeatherOutlook {
  rain_total_24h_mm: number;
  first_rain_in_hours: number | null;
  rain_relief_level: "SUPPRESSION_LIKELY" | "LIGHT_DAMPENING" | "TRACE" | "DRY";
  rain_relief_text: string;
  wind_shift_alert: WindShiftAlert;
  max_temp_24h_c: number;
  min_rh_24h_pct: number;
  max_wind_24h_kmh: number;
  steps: WeatherOutlookStep[];
}

export interface LiveForecast {
  round_id: string;
  cluster_id: string;
  region: string;
  location_name?: string;
  center_lat: number;
  center_lon: number;
  hotspot_lat?: number;
  hotspot_lon?: number;
  t0_anchors?: Record<string, [number, number]>;
  t0_utc: string;
  commit_deadline_utc?: string;
  next_pass_eta_utc: string;
  horizon_hours: number;
  active_pixel_count: number;
  total_7d_detections: number;
  spread_km_7d: number;
  max_frp: number;
  risk_level: "EXTREME" | "HIGH" | "MODERATE";
  advisory_text: string;
  miner_agreement_pct: number | null;
  weather: WeatherInfo;
  weather_outlook?: WeatherOutlook;
  fire_grid_t0: number[][];
  consensus_prob_grid: number[][];
  miner_forecasts: MinerForecastItem[];
}

export interface MinerScore {
  uid: number;
  hotkey: string;
  miner_name: string;
  model_family: string;
  source?: string;
  brier_score: number;
  log_loss: number;
  proper_loss: number;
  skill_vs_static: number;
  timeliness_mult: number;
  anti_copy_mult: number;
  sybil_flag: boolean;
  copycat_flag: boolean;
  final_round_score: number;
  ema_score: number;
  normalized_weight: number;
  latency_ms: number;
  commitment_hash: string;
}

export interface VerifiedRound {
  round_id: string;
  cluster_id: string;
  region: string;
  location_name?: string;
  center_lat: number;
  center_lon: number;
  t0_utc: string;
  t1_utc: string;
  horizon_hours: number;
  voided: boolean;
  void_reason: string | null;
  cloud_cover_pct: number;
  cloud_data_status?: string;
  roi_cell_count: number;
  t0_fire_cells: number;
  t1_fire_cells: number;
  newly_ignited_cells: number;
  static_baseline_brier: number;
  static_baseline_logloss: number;
  consensus_brier: number;
  consensus_skill_vs_static: number;
  fire_grid_t0: number[][];
  consensus_prob_grid: number[][];
  ground_truth_grid_t1: number[][];
  weather: WeatherInfo;
  miner_scores: MinerScore[];
  commit_block: number | null;
  settle_block: number | null;
  commit_block_estimated?: boolean;
  set_weights_tx: string | null;
  settlement_mode?: string;
  t0_anchors?: Record<string, [number, number]>;
}

export interface MinerLeaderboardRow {
  uid: number;
  hotkey: string;
  miner_name: string;
  model_family: string;
  source?: string;
  avg_brier: number;
  avg_skill_vs_static: number;
  diagnostic_bootstrap_skill?: number | null;
  ema_score: number;
  normalized_weight: number;
  rounds_scored: number;
}

export interface SubnetStatus {
  name: string;
  phase_1_region: string;
  network: string;
  netuid: number | null;
  current_block: number | null;
  last_weights_tx: string | null;
  last_weights_mode: string;
  last_weights_block?: number | null;
  last_weights_success?: boolean | null;
  last_weights_error?: string | null;
  last_weights_fallback?: boolean | null;
  last_weights_fallback_reason?: string | null;
  last_submitted_weights?: Record<string, number> | null;
  weights_submission_skipped_reason?: string | null;
  total_detections_7d: number;
  detections_24h: number;
  latest_satellite_utc: string;
  active_clusters_count: number;
  verified_rounds_count: number;
  voided_cloud_rounds: number;
  remote_hits?: number;
  remote_misses?: number;
  pending_receipt_rounds?: number;
}

export interface FireSpreadSnapshot {
  generated_at_utc: string;
  subnet_status: SubnetStatus;
  miner_leaderboard: MinerLeaderboardRow[];
  live_forecasts: LiveForecast[];
  verified_rounds: VerifiedRound[];
}
