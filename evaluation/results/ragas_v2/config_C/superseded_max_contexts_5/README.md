# Superseded: judge limited to 5 contexts

These scores were produced with `--max-contexts 5`. Configurations B and C pass up to 8 merged
chunks to the answer step, so the judge did not see chunks 6 to 8 and grounded multi-hop claims
looked unsupported (config B multi-hop faithfulness 0.3236, overall 0.694). They were re-scored
with every context the generator saw (`--max-contexts 8`); the files one level up are current.
Kept as evidence of the measurement bug. Config C's run here was stopped after its first case.
