-- Hourly purge of the rate-limit IP log (public.receptionist_hits).
--
-- The edge functions only prune these rows opportunistically (a ~2% chance on
-- each later request), so on a quiet site IP addresses stayed for months. The
-- rate limiter looks back one hour, so older rows serve no purpose. This job
-- deletes them every hour, which makes the privacy policy's promise true:
-- IP addresses are deleted within two hours.
--
-- Idempotent: safe to re-run.

create extension if not exists pg_cron;

-- Replace any earlier version of the job.
select cron.unschedule(jobid)
from cron.job
where jobname = 'purge-receptionist-hits';

select cron.schedule(
  'purge-receptionist-hits',
  '17 * * * *',  -- every hour at :17
  $$delete from public.receptionist_hits where created_at < now() - interval '1 hour'$$
);

-- Clear the backlog now rather than waiting for the first run.
delete from public.receptionist_hits where created_at < now() - interval '1 hour';

comment on table public.receptionist_hits is
  'Per-IP request log for the ai-receptionist and contact rate limiters. Rows older than 1 hour are deleted hourly by the pg_cron job purge-receptionist-hits (and opportunistically by the edge functions).';
