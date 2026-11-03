
export type SeasonType = "summer" | "winter" | "monsoon";
export type PriceProfileType = "tou_standard" | "tou_critical_peak" | "flat";
export type PolicyType = "mappo" | "independent_ppo" | "rule_based_tou" | "no_control";

export interface AgentHardwareSpec {
  agent_id: string;
  der_type: "solar_battery_home" | "ev_charger_home" | "flexible_commercial";
  battery_capacity_kwh: number;
  max_charge_kw: number;
  max_discharge_kw: number;
  charge_efficiency: number;
  discharge_efficiency: number;
  max_solar_kw: number;
  max_base_load_kw: number;
  flexible_load_ratio: number;
  initial_soc: number;
}

export interface Scenario {
  scenario_id: string;
  name: string;
  num_agents: number;
  horizon_hours: number;
  season: SeasonType;
  price_profile: PriceProfileType;
  noise_std: number;
  seed: number;
  created_at: string;
  agent_specs: AgentHardwareSpec[];
}

export interface AgentStepTelemetry {
  step: number;
  hour: number;
  price: number;
  solar_kw: number;
  base_demand_kw: number;
  battery_kw: number;
  flex_delta_kw: number;
  net_load_kw: number;
  baseline_net_load_kw: number;
  soc: number;
  cost_usd: number;
  grid_load_kw: number;
  baseline_grid_load_kw: number;
  target_grid_load_kw: number;
  shared_grid_penalty: number;
  reward: number;
  action?: [number, number];
}

export interface SimulationStepRecord {
  step: number;
  hour: number;
  price: number;
  grid_load_kw: number;
  baseline_grid_load_kw: number;
  target_grid_load_kw: number;
  total_cost_usd: number;
  baseline_cost_usd?: number;
  mean_reward: number;
  agents: Record<string, AgentStepTelemetry>;
}

export interface RunMetricsSummary {
  policy_name: string;
  peak_load_kw: number;
  baseline_peak_load_kw: number;
  peak_reduction_pct: number;
  total_cost_usd: number;
  baseline_total_cost_usd: number;
  cost_reduction_pct: number;
  load_variance_kw2: number;
  baseline_load_variance_kw2: number;
  variance_reduction_pct: number;
  mean_battery_cycles: number;
  peak_to_avg_ratio: number;
  total_reward: number;
}

export interface MethodComparisonEntry {
  policy_name: string;
  num_eval_episodes: number;
  peak_load_kw: number;
  total_cost_usd: number;
  load_variance_kw2: number;
  mean_battery_cycles: number;
  peak_to_avg_ratio: number;
  total_reward: number;
  peak_reduction_pct?: number;
  cost_reduction_pct?: number;
  variance_reduction_pct?: number;
  sample_trajectory: SimulationStepRecord[];
}

export interface TrainingHistoryPoint {
  episode: number;
  reward: number;
  peak_load_kw: number;
  total_cost_usd: number;
  load_variance_kw2: number;
  policy_loss: number;
  value_loss: number;
}

export interface TrainingCurvesPayload {
  metadata: {
    num_agents: number;
    horizon_hours: number;
    season: string;
    price_profile: string;
    mappo_episodes: number;
    ippo_episodes: number;
  };
  ippo_reward_curve: number[];
  mappo_reward_curve: number[];
  mappo_training_history: TrainingHistoryPoint[];
}
