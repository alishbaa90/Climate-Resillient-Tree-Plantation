-- Run this once in Supabase: SQL Editor -> New query -> paste -> Run.
-- It creates the table for the thumbs up / down feedback. Each person can only add and see their own rows.
-- You (the owner) read all rows in Table Editor -> feedback.

create table if not exists public.feedback (
  id              uuid primary key default gen_random_uuid(),
  user_id         uuid not null default auth.uid() references auth.users(id) on delete cascade,
  conversation_id uuid,
  rating          text not null check (rating in ('up', 'down')),
  comment         text check (char_length(comment) <= 1000),
  question        text not null check (char_length(question) <= 500),
  answer          text check (char_length(answer) <= 4000),
  answer_type     text check (answer_type in ('answer', 'partial', 'unavailable', 'reference')),
  config          text,
  created_at      timestamptz not null default now()
);

alter table public.feedback enable row level security;

drop policy if exists "feedback insert own" on public.feedback;
create policy "feedback insert own" on public.feedback
  for insert to authenticated with check (user_id = auth.uid());

drop policy if exists "feedback read own" on public.feedback;
create policy "feedback read own" on public.feedback
  for select to authenticated using (user_id = auth.uid());

grant select, insert on public.feedback to authenticated;

create index if not exists feedback_created_idx on public.feedback (created_at desc);