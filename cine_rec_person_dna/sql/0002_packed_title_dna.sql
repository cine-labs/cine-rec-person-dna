-- the request path's copy of each title's DNA, packed at build time:
-- little-endian float32, the parts of store.DNA_PARTS end to end, a missing
-- part as zeros; `dims` gives each part's length. Reading these is a copy;
-- reading the real[] columns costs a Python float per element.
ALTER TABLE ext_person_dna.title_dna
    ADD COLUMN IF NOT EXISTS dna         bytea,
    ADD COLUMN IF NOT EXISTS dims        integer[],
    ADD COLUMN IF NOT EXISTS overview_f4 bytea;
