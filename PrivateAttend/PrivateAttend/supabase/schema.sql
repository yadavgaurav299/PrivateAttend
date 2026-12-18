-- Run this once in Supabase: Dashboard > SQL Editor > New query > paste > Run.
create table if not exists students (
  roll_no text primary key,
  name text not null,
  department text not null,
  created_at timestamptz default now()
);

create table if not exists professors (
  professor_id text primary key,
  name text not null,
  code text,
  subjects jsonb default '[]'::jsonb,
  created_at timestamptz default now()
);

create table if not exists classes (
  class_id integer primary key,
  professor_id text,
  course text,
  date text,
  status text default 'active',
  started_at text,
  closed_at text,
  created_at timestamptz default now()
);

create table if not exists attendance (
  id bigint generated always as identity primary key,
  class_id integer,
  course text,
  professor_id text,
  roll_no text not null,
  name text,
  department text,
  score double precision,
  timestamp text,
  created_at timestamptz default now()
);
create unique index if not exists attendance_class_student
  on attendance (class_id, roll_no) where class_id is not null;

-- Lock the tables: the public "anon" key gets no access.
-- Only the server's service_role key (which bypasses RLS) can read/write.
alter table students   enable row level security;
alter table professors enable row level security;
alter table classes    enable row level security;
alter table attendance enable row level security;
