-- Quantization Supabase schema
-- Run in the Supabase SQL Editor.
-- Safe to re-run: existing tables and indexes are not recreated or altered.
-- For an existing news table with a different primary key, also run
-- supabase/migration_20261216_upsert_keys.sql.

-- News and disclosures shared by CNINFO, Tavily, and Finnhub.
create table if not exists public.news (
    date        date not null,
    code        text not null,
    title       text not null,
    url         text,
    source      text not null,
    summary     text,
    created_at  timestamptz not null default now(),

    -- news_ingest explicitly uses ON CONFLICT (date, code, title).
    constraint news_pkey primary key (date, code, title)
);

create index if not exists news_date_idx
    on public.news (date desc);

create index if not exists news_code_date_idx
    on public.news (code, date desc);


-- Daily output snapshots. regime includes HKMA; commentary includes LLM output.
create table if not exists public.snapshots (
    date        date not null,
    kind        text not null,
    payload     jsonb not null,
    created_at  timestamptz not null default now(),

    constraint snapshots_pkey primary key (date, kind)
);

create index if not exists snapshots_kind_date_idx
    on public.snapshots (kind, date desc);


-- Shared read-through API response cache used by src/data_providers/api_cache.py.
-- Providers check expires_at before requesting external data.
create table if not exists public.api_cache (
    provider    text not null,
    cache_key   text not null,
    payload     jsonb not null,
    fetched_at  timestamptz not null default now(),
    expires_at  timestamptz not null,

    constraint api_cache_pkey primary key (provider, cache_key)
);

create index if not exists api_cache_expires_idx
    on public.api_cache (expires_at);

create index if not exists api_cache_fetched_idx
    on public.api_cache (fetched_at desc);

-- If RLS is enabled, use the same service-role access pattern as the existing
-- bars/snapshots tables. Do not grant anonymous write access.
