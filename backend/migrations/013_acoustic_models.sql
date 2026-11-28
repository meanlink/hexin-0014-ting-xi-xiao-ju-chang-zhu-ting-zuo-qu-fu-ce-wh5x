CREATE TABLE sweep_batches (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    room_code text NOT NULL,
    revision integer NOT NULL,
    label text NOT NULL CHECK (length(label) BETWEEN 2 AND 80),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (room_code, revision) REFERENCES layouts(room_code, revision)
);
CREATE TABLE batch_readings (
    batch_id bigint NOT NULL REFERENCES sweep_batches(id),
    reading_id bigint NOT NULL REFERENCES loop_readings(id),
    PRIMARY KEY (batch_id, reading_id)
);
CREATE TABLE acoustic_models (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    room_code text NOT NULL,
    revision integer NOT NULL,
    batch_id bigint NOT NULL REFERENCES sweep_batches(id),
    label text NOT NULL CHECK (length(label) BETWEEN 2 AND 80),
    artifact jsonb NOT NULL,
    reference_count integer NOT NULL CHECK (reference_count > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (room_code, revision) REFERENCES layouts(room_code, revision)
);
CREATE INDEX acoustic_models_room ON acoustic_models(room_code, id);
CREATE TABLE model_training_readings (
    model_id bigint NOT NULL REFERENCES acoustic_models(id),
    reading_id bigint NOT NULL REFERENCES loop_readings(id),
    PRIMARY KEY (model_id, reading_id)
);
CREATE TABLE model_duty (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id bigint NOT NULL REFERENCES acoustic_models(id),
    room_code text NOT NULL,
    revision integer NOT NULL,
    active boolean NOT NULL DEFAULT true,
    installed_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (model_id) REFERENCES acoustic_models(id),
    FOREIGN KEY (room_code, revision) REFERENCES layouts(room_code, revision),
    UNIQUE(room_code, revision, installed_at)
);
-- One active on-duty model per layout; older rows stay as rotation history.
CREATE UNIQUE INDEX model_duty_one_active ON model_duty(room_code, revision) WHERE active;
CREATE INDEX model_duty_room_time ON model_duty(room_code, installed_at DESC);
CREATE TABLE blind_tests (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    room_code text NOT NULL,
    revision integer NOT NULL,
    label text NOT NULL CHECK (length(label) BETWEEN 2 AND 80),
    candidate_model_id bigint NOT NULL REFERENCES acoustic_models(id),
    baseline_model_id bigint REFERENCES acoustic_models(id),
    status text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'retained', 'promoted', 'returned')),
    decided_at timestamptz,
    decision_note text,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (room_code, revision) REFERENCES layouts(room_code, revision)
);
CREATE INDEX blind_tests_room ON blind_tests(room_code, id DESC);
CREATE TABLE blind_test_readings (
    blind_test_id bigint NOT NULL REFERENCES blind_tests(id),
    reading_id bigint NOT NULL REFERENCES loop_readings(id),
    PRIMARY KEY (blind_test_id, reading_id)
);
CREATE TABLE blind_test_outcomes (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    blind_test_id bigint NOT NULL UNIQUE REFERENCES blind_tests(id),
    baseline_model_id bigint REFERENCES acoustic_models(id),
    candidate_model_id bigint NOT NULL REFERENCES acoustic_models(id),
    baseline_false_alarms integer,
    candidate_false_alarms integer,
    decision text NOT NULL CHECK (decision IN ('retained', 'promoted', 'returned')),
    note text,
    decided_at timestamptz NOT NULL DEFAULT now()
);
-- Global single-purpose registry: one normal sweep can feed one training run
-- or one blind test, never both, never twice.
CREATE TABLE sweep_usage (
    reading_id bigint NOT NULL PRIMARY KEY REFERENCES loop_readings(id),
    model_id bigint REFERENCES acoustic_models(id),
    blind_test_id bigint REFERENCES blind_tests(id),
    CHECK (
        (model_id IS NOT NULL AND blind_test_id IS NULL)
        OR (model_id IS NULL AND blind_test_id IS NOT NULL)
    )
);
