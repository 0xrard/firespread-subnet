-- FireSpread Subnet — Supabase Postgres Schema
-- Paste this into Supabase SQL Editor to enable live dynamic persistence for the Vercel frontend.

create table if not exists public.subnet_status (
  id integer primary key default 1,
  network text not null default 'test',
  netuid integer,
  current_block bigint,
  last_weights_tx text,
  last_weights_mode text,
  last_weights_block bigint,
  last_weights_success boolean,
  last_weights_error text,
  last_weights_fallback boolean,
  last_weights_fallback_reason text,
  last_submitted_weights jsonb,
  total_detections_7d integer not null default 0,
  detections_24h integer not null default 0,
  active_clusters_count integer not null default 0,
  verified_rounds_count integer not null default 0,
  updated_at timestamptz not null default now()
);

alter table public.subnet_status add column if not exists last_weights_mode text;
alter table public.subnet_status add column if not exists last_weights_block bigint;
alter table public.subnet_status add column if not exists last_weights_success boolean;
alter table public.subnet_status add column if not exists last_weights_error text;
alter table public.subnet_status add column if not exists last_weights_fallback boolean;
alter table public.subnet_status add column if not exists last_weights_fallback_reason text;
alter table public.subnet_status add column if not exists last_submitted_weights jsonb;

create table if not exists public.miner_leaderboard (
  uid integer primary key,
  hotkey text not null,
  miner_name text not null,
  model_family text not null,
  avg_brier double precision not null default 0,
  avg_skill_vs_static double precision not null default 0,
  ema_score double precision not null default 0,
  normalized_weight double precision not null default 0,
  rounds_scored integer not null default 0,
  updated_at timestamptz not null default now()
);

create table if not exists public.live_forecasts (
  cluster_id text primary key,
  region text not null,
  center_lat double precision not null,
  center_lon double precision not null,
  t0_utc timestamptz not null,
  horizon_hours double precision not null default 12,
  active_pixel_count integer not null default 0,
  max_frp double precision not null default 0,
  risk_level text not null default 'MODERATE',
  advisory_text text not null,
  payload jsonb not null,
  updated_at timestamptz not null default now()
);

create table if not exists public.verified_rounds (
  round_id text primary key,
  cluster_id text not null,
  region text not null,
  center_lat double precision not null,
  center_lon double precision not null,
  t0_utc timestamptz not null,
  t1_utc timestamptz not null,
  horizon_hours double precision not null,
  voided boolean not null default false,
  cloud_cover_pct double precision not null default 0,
  consensus_brier double precision not null default 0,
  static_baseline_brier double precision not null default 0,
  consensus_skill_vs_static double precision not null default 0,
  commit_block bigint,
  settle_block bigint,
  payload jsonb not null
);

-- Enable & enforce Row-Level Security with strict read-only public access (B-11)
alter table public.subnet_status enable row level security;
alter table public.miner_leaderboard enable row level security;
alter table public.live_forecasts enable row level security;
alter table public.verified_rounds enable row level security;

alter table public.subnet_status force row level security;
alter table public.miner_leaderboard force row level security;
alter table public.live_forecasts force row level security;
alter table public.verified_rounds force row level security;

revoke insert, update, delete, truncate on public.subnet_status from anon, authenticated;
revoke insert, update, delete, truncate on public.miner_leaderboard from anon, authenticated;
revoke insert, update, delete, truncate on public.live_forecasts from anon, authenticated;
revoke insert, update, delete, truncate on public.verified_rounds from anon, authenticated;

drop policy if exists "Public read subnet_status" on public.subnet_status;
drop policy if exists "Public read miner_leaderboard" on public.miner_leaderboard;
drop policy if exists "Public read live_forecasts" on public.live_forecasts;
drop policy if exists "Public read verified_rounds" on public.verified_rounds;

create policy "Public read subnet_status" on public.subnet_status for select to anon, authenticated using (true);
create policy "Public read miner_leaderboard" on public.miner_leaderboard for select to anon, authenticated using (true);
create policy "Public read live_forecasts" on public.live_forecasts for select to anon, authenticated using (true);
create policy "Public read verified_rounds" on public.verified_rounds for select to anon, authenticated using (true);

-- Private Validator Receipt-Store & EMA state backup (service_role ONLY — ZERO public read/write!)
-- Survives GitHub Actions 7-day cache expiration / 10 GB eviction without leaking unsealed miner prob_grids.
create table if not exists public.validator_state (
  epoch text primary key,
  state jsonb not null,
  updated_at timestamptz not null default now()
);

alter table public.validator_state enable row level security;
alter table public.validator_state force row level security;
revoke all on public.validator_state from anon, authenticated;
drop policy if exists "Public read validator_state" on public.validator_state;

