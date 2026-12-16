-- Preserve existing tables and primary keys. No DROP or rebuild is needed.
-- The code uses explicit ON CONFLICT targets for these business keys.

begin;

-- Keep a one-time backup before removing duplicate business keys.
create table if not exists public.news_backup_20261216 as
select * from public.news;

delete from public.news a
using public.news b
where a.date = b.date
  and a.code = b.code
  and a.title = b.title
  and a.ctid < b.ctid;

create unique index if not exists news_date_code_title_uidx
    on public.news (date, code, title);

commit;

-- snapshots(date, kind) and api_cache(provider, cache_key) are already correct.
-- Do not modify those tables.
